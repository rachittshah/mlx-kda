#!/usr/bin/env python3
"""Build the six README figures in assets/ from measured numbers.

Run from anywhere:

    uv run python scripts/build_figures.py          # writes assets/*.svg
    uv run python scripts/build_figures.py --check  # fails if assets/ is stale

Every number drawn comes from one of two places:

* `examples/*/benchmark.csv`, read at build time (Qwen3.5 end-to-end tok/s,
  sinkhorn decode rows, gated_delta stock warm vs cold).
* The `NEON` table below: equal-iteration re-measurements and probe runs from
  the independent Gemini 4 Neon audits that gated each merge. Each entry names
  its source, and `docs/audit-measurements.md` records all of them.

Hardware for all of it: Apple M4 Max (32-core GPU, 36 GB, applegpu_g16s),
MLX 0.32.5, mlx-lm 0.32.2, battery power, December 8, 2026.

The output is deterministic: no timestamps, fixed float formatting, so a rebuild
on an unchanged tree leaves `git diff` empty. The script also checks its own
layout: every text label gets an estimated bounding box, and the build fails if
two labels overlap or a label leaves the canvas.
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

HARDWARE = "Apple M4 Max, 32-core GPU, 36 GB, applegpu_g16s"
SOFTWARE = "MLX 0.32.5, mlx-lm 0.32.2, battery power, Dec 8 2026"

# --------------------------------------------------------------------------- data
# Numbers that are not rows in a benchmark.csv. Units: microseconds unless noted.
NEON = {
    # examples/deepseek_v41_sinkhorn/README.md, "Independent equal-iteration 2-way runs" (commit 9cf467b)
    "sinkhorn_hc4_n16384": dict(warm=(208.47, 6.68, 31.23), cold=(214.19, 6.85, 31.26)),
    "sinkhorn_hc16_n16384": dict(warm=(1527.61, 87.60, 17.44), cold=(1641.51, 107.65, 15.25)),
    # examples/kimi_k3_attn_res/README.md, "Equal-iteration 2-way prefill check" (commit 9cf467b)
    "kimi_k16_n128": dict(warm=(115.35, 72.45, 1.59), cold=(250.21, 166.02, 1.51)),
    # Neon re-measure of gated_delta_kda vs mlx_lm.models.gated_delta (commit 9963f8c audit);
    # benchmark.csv records 3.05x / 2.14x for the same workload, we draw the lower pair.
    "gdn_prefill_t256": dict(warm=(517.11, 178.23, 2.90), cold=(383.92, 184.84, 2.08)),
    "gdn_decode_b1": dict(warm=(14.24, 9.74, 1.46), cold=(14.41, 13.68, 1.05)),
    # examples/qwen35_fast_1_9b/README.md, isolated kernel table (160 MiB cold ring)
    "qwen_conv_prefill_4b9b": dict(warm=(433.4, 107.0, 4.05), cold=(326.4, 87.2, 3.74), dp=1),
    "qwen_conv_decode_4b9b": dict(warm=(57.2, 22.2, 2.58), cold=(57.5, 23.2, 2.48), dp=1),
    # profiler-core Neon audit (commit 0a6c108): sum kernel, warm vs DRAM-cold ring, GB/s
    "slc_sum": [
        dict(mib=8, warm_us=30.70, warm_gbs=273.3, cold_us=65.07, cold_gbs=128.9, ratio=2.12, ring=168),
        dict(mib=16, warm_us=53.86, warm_gbs=311.5, cold_us=86.24, cold_gbs=194.5, ratio=1.60, ring=176),
        dict(mib=24, warm_us=85.24, warm_gbs=295.2, cold_us=116.22, cold_gbs=216.5, ratio=1.36, ring=192),
    ],
    # profiler-core Neon audit: `mlx-kda hardware --overhead` (MTLCommandBuffer GPU / MTLCounterSampleBuffer)
    "dispatch_floor_us": 2.50,
    "counter_floor_us": 2.54,
    "dram_peak_gbs": 410.0,
}


def _read_csv(rel: str) -> list[dict[str, str]]:
    with open(EXAMPLES / rel, newline="") as fh:
        return list(csv.DictReader(fh))


def load_qwen_e2e() -> list[dict]:
    rows = _read_csv("qwen35_fast_1_9b/benchmark.csv")
    by_model: dict[str, dict] = {}
    for r in rows:
        name = r["model"].split("/")[-1]
        d = by_model.setdefault(name, {"model": name, "weights_gb": float(r["weights_gb"])})
        key = "stock" if "stock" in r["variant"] else "patched"
        d[f"{key}_decode"] = float(r["decode_tok_s"])
        d[f"{key}_prefill"] = float(r["prefill_tok_s"])
        if key == "patched":
            d["greedy"] = float(r["greedy_match"])
            d["logit_diff"] = float(r["tf_max_logit_abs_diff"])
            d["cache_diff"] = max(float(r["tf_conv_state_max_abs_diff"]), float(r["tf_recurrent_state_max_abs_diff"]))
    order = ["Qwen3.5-0.8B-4bit", "Qwen3.5-2B-4bit", "Qwen3.5-4B-4bit", "Qwen3.5-9B-4bit"]
    return [by_model[m] for m in order]


def load_sinkhorn_decode() -> dict:
    out = {}
    for r in _read_csv("deepseek_v41_sinkhorn/benchmark.csv"):
        if r["workload"] == "HC4_N1_IT20" and r["impl"] in ("baseline", "kernels.py"):
            out[(r["impl"], r["mode"])] = float(r["us_min"])
    warm = (out[("baseline", "warm")], out[("kernels.py", "warm")])
    cold = (out[("baseline", "cold")], out[("kernels.py", "cold")])
    return dict(warm=(*warm, round(warm[0] / warm[1], 2)), cold=(*cold, round(cold[0] / cold[1], 2)))


def load_gdn_stock_contention() -> tuple[float, float]:
    for r in _read_csv("gated_delta_kda/benchmark.csv"):
        if r["workload"] == "prefill_t256":
            return float(r["warm_base_us"]), float(r["cold_base_us"])
    raise SystemExit("prefill_t256 missing from gated_delta_kda/benchmark.csv")


# --------------------------------------------------------------------------- svg kit
PAL = dict(
    page="#0b0b0b", card="#131313", edge="#262626", text="#a3a3a3", strong="#e6e6e6", muted="#6e6e6e",
    hi="#d4d4d4", mid="#6a6a6a", lo="#3e3e3e", faint="#2a2a2a", lit="#ffffff",
    warm="#f2a65a", cold="#6b9bff", good="#6be0a0", bad="#ff6b6b",
    top="#262626", side_r="#181818", side_l="#1d1d1d",
)
SANS = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "'SF Mono', SFMono-Regular, ui-monospace, Menlo, Consolas, monospace"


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

    def text(self, x, y, s, size=13, fill=None, weight=400, mono=False, anchor="start", track=0.0, check=True):
        fill = fill or PAL["text"]
        per = (0.61 if mono else 0.57) * size * (1.06 if weight >= 600 else 1.0) + track
        width = per * len(s)
        x0 = {"start": x, "middle": x - width / 2, "end": x - width}[anchor]
        if check:
            self.boxes.append((x0, y - size * 0.80, x0 + width, y + size * 0.22, s))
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

    def line(self, x1, y1, x2, y2, stroke=None, sw=1, dash=None, opacity=None):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        op = f' opacity="{f(opacity)}"' if opacity is not None else ""
        self.add(
            f'<line x1="{f(x1)}" y1="{f(y1)}" x2="{f(x2)}" y2="{f(y2)}" stroke="{stroke or PAL["mid"]}" '
            f'stroke-width="{f(sw)}" stroke-linecap="round"{da}{op}/>'
        )

    def poly(self, pts, fill, stroke=None, sw=0.8, opacity=None):
        d = " ".join(f"{f(x)},{f(y)}" for x, y in pts)
        st = f' stroke="{stroke}" stroke-width="{f(sw)}" stroke-linejoin="round"' if stroke else ""
        op = f' opacity="{f(opacity)}"' if opacity is not None else ""
        self.add(f'<polygon points="{d}" fill="{fill}"{st}{op}/>')

    def circle(self, cx, cy, r, fill="none", stroke="none", sw=1):
        self.add(f'<circle cx="{f(cx)}" cy="{f(cy)}" r="{f(r)}" fill="{fill}" stroke="{stroke}" stroke-width="{f(sw)}"/>')

    def card(self) -> None:
        self.rect(0, 0, self.w, self.h, fill=PAL["page"])
        self.rect(12, 12, self.w - 24, self.h - 24, fill=PAL["card"], stroke=PAL["edge"], rx=18)

    def check_layout(self) -> None:
        m = 14
        for x0, y0, x1, y1, s in self.boxes:
            if x0 < m or y0 < m or x1 > self.w - m or y1 > self.h - m:
                raise SystemExit(f"[{self.title}] label leaves the card: {s!r} ({x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f})")
        for i, a in enumerate(self.boxes):
            for b in self.boxes[i + 1 :]:
                if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                    raise SystemExit(f"[{self.title}] labels overlap: {a[4]!r} and {b[4]!r}")

    def render(self) -> str:
        self.check_layout()
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}" role="img" aria-labelledby="t d">\n'
            f'<title id="t">{esc(self.title)}</title>\n<desc id="d">{esc(self.desc)}</desc>\n'
        )
        return head + "\n".join(self.parts) + "\n</svg>\n"


# --------------------------------------------------------------------------- isometric helpers
C30, S30 = math.cos(math.radians(30)), 0.5


class Iso:
    def __init__(self, ox: float, oy: float, s: float):
        self.ox, self.oy, self.s = ox, oy, s

    def p(self, x, y, z=0.0):
        return (self.ox + (x - y) * C30 * self.s, self.oy + (x + y) * S30 * self.s - z * self.s)

    def box(self, cv: Canvas, x, y, z, w, d, h, top=None, left=None, right=None, stroke=None):
        """Extruded box. Visible faces: top, +y face (left on screen), +x face (right on screen)."""
        P = self.p
        top = top or PAL["top"]
        left = left or PAL["side_l"]
        right = right or PAL["side_r"]
        stroke = stroke or PAL["lo"]
        cv.poly([P(x, y + d, z), P(x + w, y + d, z), P(x + w, y + d, z + h), P(x, y + d, z + h)], left, stroke, 0.7)
        cv.poly([P(x + w, y, z), P(x + w, y + d, z), P(x + w, y + d, z + h), P(x + w, y, z + h)], right, stroke, 0.7)
        cv.poly([P(x, y, z + h), P(x + w, y, z + h), P(x + w, y + d, z + h), P(x, y + d, z + h)], top, stroke, 0.7)

    def flat(self, cv: Canvas, x, y, z, w, d, fill, stroke=None, opacity=None):
        P = self.p
        cv.poly([P(x, y, z), P(x + w, y, z), P(x + w, y + d, z), P(x, y + d, z)], fill, stroke, 0.7, opacity)


def marker(cv: Canvas, x, y, n: str) -> None:
    cv.circle(x, y, 9, fill=PAL["card"], stroke=PAL["hi"], sw=1.2)
    cv.text(x, y + 4, n, size=11, fill=PAL["strong"], weight=700, mono=True, anchor="middle", check=False)


# --------------------------------------------------------------------------- figure 1: hero
def build_hero() -> str:
    cv = Canvas(
        1200, 630,
        "mlx-kda: kernel verification rig on Apple M4 Max",
        "Isometric drawing of an M4 Max package with 32 GPU cores, the 36 MB system level cache and a 192 MiB "
        "DRAM-cold buffer ring, next to four measured speedups over stock mlx-lm Metal kernels: 31.26x DRAM-cold "
        "DeepSeek-V4.1 sinkhorn, 4.05x warm Qwen3.5 fused conv and QK norm, 2.90x warm vector-gated DeltaNet, "
        "1.59x warm Kimi-K3 attn_res_combine.",
    )
    cv.card()
    cv.text(48, 66, "mlx-kda", size=30, fill=PAL["lit"], weight=700)
    cv.text(48, 96, "Kernel design agents for Apple Silicon and MLX. Profile without Xcode, verify every candidate.",
            size=15, fill=PAL["text"])
    cv.text(1152, 54, "APPLE M4 MAX / 32-CORE GPU / 36 GB", size=11, fill=PAL["muted"], mono=True, anchor="end", track=0.6)
    cv.text(1152, 72, "applegpu_g16s / MLX 0.32.5", size=11, fill=PAL["muted"], mono=True, anchor="end", track=0.6)

    # ---- drawing: package, GPU cores, SLC, DRAM, cold ring
    iso = Iso(ox=330, oy=190, s=9.6)
    cx, cy, R = 11.0, 11.0, 17.5
    n_slots = 24
    slots = []
    for i in range(n_slots):
        t = 2 * math.pi * i / n_slots + 0.13
        slots.append((cx + R * math.cos(t), cy + R * math.sin(t)))
    behind = [s for s in slots if (s[0] + s[1]) < (cx + cy) + 2]
    front = [s for s in slots if (s[0] + s[1]) >= (cx + cy) + 2]

    def ring_arc(sign: int) -> None:
        pts = []
        for k in range(181):
            t = 2 * math.pi * k / 180
            x, y = cx + R * math.cos(t), cy + R * math.sin(t)
            if (sign < 0 and x + y < cx + cy) or (sign > 0 and x + y >= cx + cy):
                pts.append(iso.p(x, y, 0))
            elif pts:
                cv.add('<polyline points="%s" fill="none" stroke="%s" stroke-width="1" stroke-dasharray="2 4"/>'
                       % (" ".join(f"{f(a)},{f(b)}" for a, b in pts), PAL["cold"]))
                pts = []
        if pts:
            cv.add('<polyline points="%s" fill="none" stroke="%s" stroke-width="1" stroke-dasharray="2 4"/>'
                   % (" ".join(f"{f(a)},{f(b)}" for a, b in pts), PAL["cold"]))

    cv.add('<clipPath id="floorclip"><rect x="40" y="116" width="676" height="360" rx="10"/></clipPath>')
    cv.add('<g clip-path="url(#floorclip)">')
    floor = [iso.p(-9, -9), iso.p(31, -9), iso.p(31, 31), iso.p(-9, 31)]
    cv.poly(floor, "#101010", PAL["faint"], 0.6)
    for g in range(-9, 32, 4):
        cv.line(*iso.p(g, -9), *iso.p(g, 31), stroke=PAL["faint"], sw=0.5, opacity=0.55)
        cv.line(*iso.p(-9, g), *iso.p(31, g), stroke=PAL["faint"], sw=0.5, opacity=0.55)
    cv.add("</g>")

    ring_arc(-1)
    for (x, y) in sorted(behind, key=lambda s: s[0] + s[1]):
        iso.box(cv, x - 0.9, y - 0.9, 0, 1.8, 1.8, 0.5, top="#1f2a3d", left="#141b27", right="#111722", stroke="#2e3f5e")

    # substrate and lid
    iso.box(cv, 0, 0, 0, 22, 22, 1.2, top="#1a1a1a", left="#151515", right="#121212", stroke=PAL["lo"])
    # GPU die with 32 cores (4 x 8)
    iso.box(cv, 1.5, 1.5, 1.2, 12.4, 19.0, 0.5, top="#202020", stroke=PAL["mid"])
    cores = []
    for ix in range(4):
        for iy in range(8):
            cores.append((1.95 + ix * 3.0, 1.95 + iy * 2.3))
    for (x, y) in sorted(cores, key=lambda c: c[0] + c[1]):
        iso.box(cv, x, y, 1.7, 2.5, 1.85, 0.45, top="#2c2c2c", left="#1e1e1e", right="#191919", stroke="#4a4a4a")
    # SLC slab (lit accent: the part the reader should watch)
    iso.box(cv, 15.2, 1.5, 1.2, 5.3, 8.6, 1.5, top="#3a2c1c", left="#2a2016", right="#231b12", stroke=PAL["warm"])
    # unified memory packages
    iso.box(cv, 15.2, 11.6, 1.2, 5.3, 4.1, 1.1, top="#1f2a3d", left="#141b27", right="#111722", stroke="#3a5280")
    iso.box(cv, 15.2, 16.4, 1.2, 5.3, 4.1, 1.1, top="#1f2a3d", left="#141b27", right="#111722", stroke="#3a5280")

    lit_slot = max(front, key=lambda s: s[0] + s[1] - abs(s[0] - s[1]) * 0.3)
    for (x, y) in sorted(front, key=lambda s: s[0] + s[1]):
        if (x, y) == lit_slot:
            iso.box(cv, x - 0.9, y - 0.9, 0, 1.8, 1.8, 0.5, top=PAL["cold"], left="#3d5fa8", right="#2f4b86", stroke=PAL["lit"])
        else:
            iso.box(cv, x - 0.9, y - 0.9, 0, 1.8, 1.8, 0.5, top="#1f2a3d", left="#141b27", right="#111722", stroke="#2e3f5e")
    ring_arc(+1)

    # markers + callouts (leader lines to the free margins of the drawing)
    gx, gy = iso.p(7.7, 11.0, 2.2)
    sx, sy = iso.p(17.85, 5.8, 2.7)
    rx_, ry_ = iso.p(*lit_slot, 0.5)
    m1 = (110, 168)
    m2 = (600, 168)
    m3 = (600, 440)
    cv.line(gx, gy, m1[0] + 9, m1[1], stroke=PAL["mid"], sw=0.8)
    cv.line(sx, sy, m2[0] - 9, m2[1], stroke=PAL["warm"], sw=0.8)
    cv.line(rx_, ry_, m3[0] - 9, m3[1], stroke=PAL["cold"], sw=0.8)
    cv.circle(gx, gy, 2.4, fill=PAL["lit"])
    cv.circle(sx, sy, 2.4, fill=PAL["warm"])
    cv.circle(rx_, ry_, 2.4, fill=PAL["lit"])
    marker(cv, *m1, "1")
    marker(cv, *m2, "2")
    marker(cv, *m3, "3")
    cv.text(m1[0] - 50, m1[1] + 26, "32 GPU cores", size=12, fill=PAL["strong"], weight=600)
    cv.text(m1[0] - 50, m1[1] + 42, "applegpu_g16s", size=11, fill=PAL["muted"], mono=True)
    cv.text(m2[0] + 18, m2[1] - 4, "36 MB SLC", size=12, fill=PAL["warm"], weight=600)
    cv.text(m2[0] + 18, m2[1] + 12, "warm trap", size=11, fill=PAL["muted"], mono=True)
    cv.text(m3[0] + 18, m3[1] - 4, ">=192 MiB ring", size=12, fill=PAL["cold"], weight=600)
    cv.text(m3[0] + 18, m3[1] + 12, "DRAM-cold timing", size=11, fill=PAL["muted"], mono=True)

    # ---- right column: readout
    X = 760
    cv.line(X - 22, 140, X - 22, 470, stroke=PAL["faint"], sw=1)
    cv.text(X, 150, "SPEEDUP VS STOCK MLX-LM METAL KERNEL", size=11, fill=PAL["muted"], mono=True, track=0.8)
    rows = [
        ("31.26x", "DRAM-COLD", "DeepSeek-V4.1 sinkhorn", "31.23x warm, HC4 N16384 prefill", PAL["cold"]),
        ("4.05x", "SLC-WARM", "Qwen3.5 fused conv + QK norm", "3.74x cold (160 MiB ring), S=512", PAL["warm"]),
        ("2.90x", "SLC-WARM", "Vector-gated DeltaNet (KDA)", "2.08x cold, T=256 prefill", PAL["warm"]),
        ("1.59x", "SLC-WARM", "Kimi-K3 attn_res_combine", "1.51x cold, K16 N128 D7168", PAL["warm"]),
    ]
    y = 196
    for big, mode, name, detail, col in rows:
        cv.text(X, y + 8, big, size=34, fill=PAL["lit"], weight=700, mono=True)
        cv.text(X, y + 28, mode, size=10, fill=col, weight=600, mono=True, track=1.0)
        cv.text(X + 168, y - 2, name, size=15, fill=PAL["strong"], weight=600)
        cv.text(X + 168, y + 18, detail, size=12, fill=PAL["text"])
        y += 72

    # ---- bottom strip: probe, verifier, audit
    stations = [
        ("PROBE", "_metal_ext.mm without Xcode", f"GPU {NEON['dispatch_floor_us']:.2f} us / counter {NEON['counter_floor_us']:.2f} us floor"),
        ("VERIFY", "5 gates on every candidate", "accuracy, strided, canary, -inf, determinism"),
        ("AUDIT", "Gemini 4 Neon cross-model review", "real bugs caught in 5 of 5 branches"),
    ]
    bx, bw, gap = 48, 357, 16
    for i, (tag, title, line) in enumerate(stations):
        x0 = bx + i * (bw + gap)
        cv.rect(x0, 492, bw, 92, fill="#161616", stroke=PAL["edge"], rx=12)
        cv.text(x0 + 18, 518, tag, size=10, fill=PAL["muted"], mono=True, track=1.2)
        if i == 1:
            for k in range(5):
                cv.circle(x0 + bw - 22 - k * 14, 514, 4, fill=PAL["good"])
        cv.text(x0 + 18, 544, title, size=15, fill=PAL["strong"], weight=600)
        cv.text(x0 + 18, 566, line, size=12, fill=PAL["text"])
    cv.text(1152, 606, f"{HARDWARE} / {SOFTWARE}", size=10, fill=PAL["muted"], mono=True, anchor="end")
    return cv.render()


# --------------------------------------------------------------------------- figure 2: speedups
def build_speedups() -> str:
    dec = load_sinkhorn_decode()
    e2e = load_qwen_e2e()
    cv = Canvas(
        1200, 812,
        "Measured speedups over stock mlx-lm on Apple M4 Max",
        "Panel A: kernel speedups over stock mlx-lm Metal kernels, SLC-warm and DRAM-cold, log scale. "
        "Panel B: end-to-end decode tokens per second for Qwen3.5 0.8B, 2B, 4B and 9B 4-bit checkpoints, "
        "stock versus patched, with 100 percent greedy token match and zero logit difference.",
    )
    cv.card()
    cv.text(48, 62, "Measured speedups over stock mlx-lm", size=24, fill=PAL["lit"], weight=700)
    cv.text(48, 88, f"{HARDWARE}. {SOFTWARE}.", size=13, fill=PAL["text"])
    # legend
    cv.rect(850, 48, 14, 10, fill=PAL["warm"], rx=2)
    cv.text(870, 58, "SLC-warm", size=12, fill=PAL["text"])
    cv.rect(960, 48, 14, 10, fill=PAL["cold"], rx=2)
    cv.text(980, 58, "DRAM-cold (>=192 MiB ring)", size=12, fill=PAL["text"])

    cv.text(48, 132, "A  KERNELS, SPEEDUP VS STOCK (LOG SCALE)", size=11, fill=PAL["muted"], mono=True, track=0.8)
    rows = [
        ("DeepSeek-V4.1 sinkhorn", "HC4 N16384 IT20, prefill", NEON["sinkhorn_hc4_n16384"], ""),
        ("DeepSeek-V4.1 sinkhorn", "HC16 N16384 IT10", NEON["sinkhorn_hc16_n16384"], ""),
        ("Qwen3.5 fused conv + QK norm", "4B/9B prefill S=512", NEON["qwen_conv_prefill_4b9b"], "*"),
        ("Vector-gated DeltaNet (KDA)", "prefill T=256, bf16", NEON["gdn_prefill_t256"], ""),
        ("Qwen3.5 fused conv + QK norm", "4B/9B decode S=1", NEON["qwen_conv_decode_4b9b"], "*"),
        ("Kimi-K3 attn_res_combine", "K16 N128 D7168, bf16", NEON["kimi_k16_n128"], ""),
        ("Vector-gated DeltaNet (KDA)", "decode B=1 T=1", NEON["gdn_decode_b1"], ""),
        ("DeepSeek-V4.1 sinkhorn", "HC4 N1 IT20, decode", dec, ""),
    ]
    x_axis0, x_axis1 = 360, 900
    lmax = math.log2(32)

    def xs(v: float) -> float:
        return x_axis0 + (x_axis1 - x_axis0) * (math.log2(max(v, 1.0)) / lmax)

    top = 156
    row_h = 46
    bottom = top + row_h * len(rows)
    for t in (1, 2, 4, 8, 16, 32):
        x = xs(t)
        cv.line(x, top - 6, x, bottom, stroke=PAL["faint"], sw=1, dash="2 4" if t != 1 else None)
        cv.text(x, bottom + 18, f"{t}x", size=11, fill=PAL["muted"], mono=True, anchor="middle")
    for i, (name, wl, d, star) in enumerate(rows):
        y = top + i * row_h
        cv.text(48, y + 16, name + star, size=14, fill=PAL["strong"], weight=600)
        cv.text(48, y + 33, wl, size=11, fill=PAL["muted"], mono=True)
        for j, (mode, col) in enumerate((("warm", PAL["warm"]), ("cold", PAL["cold"]))):
            base, new, sp = d[mode]
            by = y + 6 + j * 16
            cv.rect(x_axis0, by, max(xs(sp) - x_axis0, 2), 12, fill=col, rx=2, opacity=0.92)
            cv.text(xs(sp) + 8, by + 10, f"{sp:.2f}x", size=12, fill=PAL["strong"], weight=600, mono=True)
            dp = d.get("dp", 2)
            cv.text(1152, by + 10, f"{base:.{dp}f} -> {new:.{dp}f} us", size=11, fill=PAL["muted"], mono=True,
                    anchor="end")
    cv.text(48, bottom + 42,
            "* Qwen3.5 kernel rows use the profiler's 160 MiB cold ring. Sinkhorn prefill, Kimi and DeltaNet rows "
            "are equal-iteration 2-way re-measures from the Neon audits.",
            size=11, fill=PAL["muted"])

    # ---- panel B
    pb = bottom + 86
    cv.text(48, pb, "B  QWEN3.5 4-BIT END TO END, DECODE TOK/S (P=512, N=128)", size=11, fill=PAL["muted"], mono=True, track=0.8)
    cv.rect(850, pb - 10, 14, 10, fill=PAL["mid"], rx=2)
    cv.text(870, pb, "stock mlx-lm", size=12, fill=PAL["text"])
    cv.rect(970, pb - 10, 14, 10, fill=PAL["hi"], rx=2)
    cv.text(990, pb, "patch_qwen35_model", size=12, fill=PAL["text"])
    bx0, bx1 = 360, 760
    vmax = 300.0
    yb = pb + 22
    for k, r in enumerate(e2e):
        y = yb + k * 40
        cv.text(48, y + 15, r["model"], size=14, fill=PAL["strong"], weight=600)
        cv.text(260, y + 15, f"{r['weights_gb']:.2f} GB", size=11, fill=PAL["muted"], mono=True)
        w_s = (bx1 - bx0) * r["stock_decode"] / vmax
        w_p = (bx1 - bx0) * r["patched_decode"] / vmax
        cv.rect(bx0, y + 2, w_s, 10, fill=PAL["mid"], rx=2)
        cv.rect(bx0, y + 14, w_p, 10, fill=PAL["hi"], rx=2)
        ratio = r["patched_decode"] / r["stock_decode"]
        cv.text(bx0 + w_p + 8, y + 23, f"{r['stock_decode']:.1f} -> {r['patched_decode']:.1f} ({ratio:.2f}x)",
                size=12, fill=PAL["strong"], mono=True)
        gm = f"{r['greedy'] * 100:.1f}% greedy, diff {r['logit_diff']:.1f}"
        cv.text(1152, y + 15, gm, size=11, fill=PAL["good"], mono=True, anchor="end")
    return cv.render()


# --------------------------------------------------------------------------- figure 3: traps
def build_traps() -> str:
    slc = NEON["slc_sum"]
    stock_warm, stock_cold = load_gdn_stock_contention()
    cv = Canvas(
        1200, 720,
        "The SLC cache mirage and five bugs caught before merge",
        "Left: a sum kernel on an M4 Max reads 273.3 GB/s with an 8 MiB input that stays in the 36 MB system level "
        "cache, and 128.9 GB/s from DRAM, a 2.12x inflation. Stock gated_delta prefill runs slower warm than cold. "
        "Right: five real bugs the 5-gate verifier and the Gemini 4 Neon audit caught before merge.",
    )
    cv.card()
    cv.text(48, 62, "The cache mirage, and five bugs caught before merge", size=24, fill=PAL["lit"], weight=700)
    cv.text(48, 88, f"{HARDWARE}. {SOFTWARE}.", size=13, fill=PAL["text"])

    # ---- left: bandwidth bars
    cv.text(48, 132, "SUM KERNEL BANDWIDTH, SAME INPUT VS ROTATING RING", size=11, fill=PAL["muted"], mono=True, track=0.8)
    x0, y0, x1, y1 = 96, 160, 560, 470
    gmax = 450.0

    def yv(g: float) -> float:
        return y1 - (y1 - y0) * g / gmax

    for g in (0, 100, 200, 300, 400):
        cv.line(x0, yv(g), x1, yv(g), stroke=PAL["faint"], sw=1)
        cv.text(x0 - 10, yv(g) + 4, str(g), size=11, fill=PAL["muted"], mono=True, anchor="end")
    peak = NEON["dram_peak_gbs"]
    cv.line(x0, yv(peak), x1, yv(peak), stroke=PAL["bad"], sw=1, dash="5 4")
    cv.text(x1, yv(peak) - 8, f"DRAM peak {peak:.0f} GB/s", size=11, fill=PAL["bad"], mono=True, anchor="end")
    gw = (x1 - x0) / len(slc)
    for i, s in enumerate(slc):
        gx = x0 + i * gw + gw * 0.18
        bw = gw * 0.28
        for j, (key, col) in enumerate((("warm_gbs", PAL["warm"]), ("cold_gbs", PAL["cold"]))):
            v = s[key]
            bx = gx + j * (bw + 6)
            cv.rect(bx, yv(v), bw, y1 - yv(v), fill=col, rx=2, opacity=0.92)
            cv.text(bx + bw / 2, yv(v) - 8, f"{v:.1f}", size=11, fill=PAL["strong"], mono=True, anchor="middle")
        mid = gx + bw + 3
        cv.text(mid, y1 + 20, f"{s['mib']} MiB input", size=12, fill=PAL["strong"], weight=600, anchor="middle")
        cv.text(mid, y1 + 38, f"{s['ratio']:.2f}x inflated", size=11,
                fill=PAL["warm"] if i == 0 else PAL["muted"], mono=True, anchor="middle")
    cv.rect(96, 528, 14, 10, fill=PAL["warm"], rx=2)
    cv.text(116, 538, "SLC-warm (same buffer)", size=12, fill=PAL["text"])
    cv.rect(300, 528, 14, 10, fill=PAL["cold"], rx=2)
    cv.text(320, 538, "DRAM-cold (168 to 192 MiB ring)", size=12, fill=PAL["text"])

    # contention mini-panel
    cv.rect(48, 562, 528, 120, fill="#161616", stroke=PAL["edge"], rx=12)
    cv.text(66, 588, "STOCK GATED_DELTA, PREFILL T=256", size=10, fill=PAL["muted"], mono=True, track=1.0)
    scale = 330 / 600.0
    cv.rect(160, 604, stock_warm * scale, 12, fill=PAL["warm"], rx=2)
    cv.text(66, 615, "warm", size=12, fill=PAL["text"], mono=True)
    cv.text(160 + stock_warm * scale + 8, 615, f"{stock_warm:.2f} us", size=12, fill=PAL["strong"], mono=True)
    cv.rect(160, 626, stock_cold * scale, 12, fill=PAL["cold"], rx=2)
    cv.text(66, 637, "cold", size=12, fill=PAL["text"], mono=True)
    cv.text(160 + stock_cold * scale + 8, 637, f"{stock_cold:.2f} us", size=12, fill=PAL["strong"], mono=True)
    cv.text(66, 664, "Warm is slower: pipelined calls hit the same q/k/g lines 128x and contend for cache banks.",
            size=11, fill=PAL["text"])

    # ---- right: five catches
    X = 620
    cv.text(X, 132, "FIVE BUGS STOPPED BY THE 5 GATES AND THE NEON AUDIT", size=11, fill=PAL["muted"], mono=True, track=0.8)
    traps = [
        ("SLC mirage in a cold ring", "verifier ring + Neon",
         "First sinkhorn 'cold' ring was 1 to 32 MiB, inside the 36 MB SLC.",
         "Rebuilt to >=192 MiB of distinct buffers."),
        ("NaN where the answer is -inf", "gate 4 + Neon",
         "Gate 4 let fast-math NaN pass when the reference was -inf.",
         "Fixed in 0a6c108; it then caught a Qwen3.5 NaN."),
        ("float32 beta cast to bf16", "Neon, gated_delta",
         "State error went from 1.31e-7 to 1.59e-3, about 12,000x.",
         "Removed the downcast; diff vs stock 5.96e-8."),
        ("bf16 weights read as float4", "Neon, Kimi-K3",
         "reinterpret_cast gave error 3.02 plus a 2x OOB read.",
         "Dtype guard; now matches upstream, 8.23e-4 to 4.12e-3."),
        ("4-bit qmm prefill drift", "Neon, Qwen3.5",
         "Fused projections changed qmm tiling: 46.1% greedy on 0.8B.",
         "qmv at decode, zero-copy row slices at prefill: 100.0%."),
    ]
    y = 160
    for k, (title, who, before, after) in enumerate(traps):
        cv.rect(X, y, 532, 92, fill="#161616", stroke=PAL["edge"], rx=12)
        cv.text(X + 18, y + 26, f"{k + 1}", size=16, fill=PAL["lit"], weight=700, mono=True)
        cv.text(X + 44, y + 26, title, size=14, fill=PAL["strong"], weight=600)
        cv.text(X + 514, y + 26, who, size=10, fill=PAL["muted"], mono=True, anchor="end")
        cv.text(X + 44, y + 50, before, size=12, fill=PAL["bad"])
        cv.text(X + 44, y + 72, after, size=12, fill=PAL["good"])
        y += 104
    return cv.render()


# --------------------------------------------------------------------------- figure 4: logo
def build_logo() -> str:
    cv = Canvas(
        1040, 176,
        "mlx-kda logo and Apple Silicon verification mark",
        "Isometric Apple Silicon GPU die emblem with a warm 36 MB SLC core, cool DRAM ring and five green "
        "verification gates beside the mlx-kda wordmark.",
    )
    cv.card()
    iso = Iso(ox=108, oy=52, s=4.1)
    # outer cold ring ticks
    for k in range(16):
        t = 2 * math.pi * k / 16 + 0.2
        rx, ry = 8.0 + 11.2 * math.cos(t), 8.0 + 11.2 * math.sin(t)
        top_c = PAL["cold"] if k == 3 else "#1f2a3d"
        st_c = PAL["lit"] if k == 3 else "#2e3f5e"
        iso.box(cv, rx - 0.85, ry - 0.85, 0, 1.7, 1.7, 0.55, top=top_c, left="#141b27", right="#111722", stroke=st_c)
    # silicon substrate + 4x4 core cluster + warm SLC block
    iso.box(cv, 1.0, 1.0, 0.3, 14.0, 14.0, 1.1, top="#1b1b1b", left="#151515", right="#121212", stroke=PAL["mid"])
    for ix in range(3):
        for iy in range(4):
            iso.box(cv, 2.0 + ix * 2.7, 2.0 + iy * 2.9, 1.4, 2.1, 2.2, 0.55,
                    top="#303030", left="#202020", right="#1a1a1a", stroke="#525252")
    iso.box(cv, 10.4, 2.0, 1.4, 3.6, 11.0, 1.25, top="#4a3520", left="#332516", right="#291d12", stroke=PAL["warm"])

    # wordmark and subtitle
    cv.text(218, 76, "mlx-kda", size=40, fill=PAL["lit"], weight=700, mono=True)
    cv.text(422, 72, "APPLE SILICON METAL KERNEL DESIGN AGENTS", size=11, fill=PAL["warm"], weight=600, mono=True, track=1.0)
    cv.text(218, 108, "Zero-Xcode Metal profiler, >=192 MiB DRAM-cold roofline, and 5-gate anti-cheat verification.",
            size=14, fill=PAL["text"])
    # 5 emerald gate pills
    gates = ["G1 ACCURACY", "G2 STRIDED", "G3 CANARY", "G4 -INF/NAN", "G5 DETERMINISM"]
    gx = 218
    for g in gates:
        w = len(g) * 7.4 + 24
        cv.rect(gx, 124, w, 24, fill="#161f1a", stroke="#294a36", rx=6)
        cv.circle(gx + 11, 136, 3.5, fill=PAL["good"])
        cv.text(gx + 20, 140, g, size=10, fill=PAL["good"], weight=600, mono=True, check=False)
        gx += w + 10
    return cv.render()


# --------------------------------------------------------------------------- figure 5: roofline
def build_roofline() -> str:
    cv = Canvas(
        1200, 590,
        "Apple M4 Max DRAM-cold roofline trajectories for four mlx-lm kernels",
        "Log-log roofline model for the 32-core Apple M4 Max (410 GB/s DRAM bandwidth, 14.7 TFLOP/s FP32 peak, "
        "35.9 FLOP/byte ridge point) showing DRAM-cold before-and-after trajectories for Kimi-K3 attn_res_combine, "
        "Qwen3.5 fused conv1d+SiLU+QKNorm, DeepSeek-V4.1 sinkhorn, and vector-gated DeltaNet.",
    )
    cv.card()
    cv.text(48, 60, "Apple M4 Max DRAM-cold roofline trajectories", size=24, fill=PAL["lit"], weight=700)
    cv.text(48, 86, "Minimal algorithmic FLOPs and I/O bytes vs measured DRAM-cold latency (32-core M4 Max: 410 GB/s, 14.7 TFLOP/s FP32).",
            size=13, fill=PAL["text"])

    # plot area: AI from 0.5 to 128 FLOP/B, perf from 64 to 32768 GFLOP/s
    x0, y0, x1, y1 = 104, 128, 774, 496
    ai_min, ai_max = 0.5, 128.0
    pf_min, pf_max = 64.0, 24000.0

    def px(ai: float) -> float:
        return x0 + (x1 - x0) * (math.log2(ai / ai_min) / math.log2(ai_max / ai_min))

    def py(gflops: float) -> float:
        return y1 - (y1 - y0) * (math.log2(gflops / pf_min) / math.log2(pf_max / pf_min))

    # grid lines
    for ai in (0.5, 1, 2, 4, 8, 16, 32, 64, 128):
        x = px(ai)
        cv.line(x, y0, x, y1, stroke=PAL["faint"], sw=1, dash="2 4" if ai not in (0.5, 128) else None)
        lbl = "0.5" if ai == 0.5 else str(int(ai))
        cv.text(x, y1 + 20, lbl, size=11, fill=PAL["muted"], mono=True, anchor="middle")
    cv.text((x0 + x1) / 2, y1 + 46, "ARITHMETIC INTENSITY (MINIMAL FLOP / DRAM BYTE, LOG SCALE)",
            size=11, fill=PAL["muted"], mono=True, anchor="middle", track=0.6)

    for gf, lbl in ((100, "0.1"), (250, "0.25"), (500, "0.5"), (1000, "1"), (2500, "2.5"), (5000, "5"), (10000, "10"), (14700, "14.7")):
        y = py(gf)
        cv.line(x0, y, x1, y, stroke=PAL["faint"], sw=1, dash="2 4")
        cv.text(x0 - 10, y + 4, lbl, size=11, fill=PAL["muted"], mono=True, anchor="end")
    cv.text(48, 114, "TFLOP/s", size=11, fill=PAL["muted"], mono=True)

    # DRAM roofline (410 GB/s -> ridge at 14700 / 410 = 35.85 FLOP/B)
    dram_bw = NEON["dram_peak_gbs"]  # 410.0 GB/s == 410 GFLOP/s per FLOP/B
    fp32_peak = 14700.0
    ridge = fp32_peak / dram_bw
    cv.line(px(ai_min), py(ai_min * dram_bw), px(ridge), py(fp32_peak), stroke=PAL["cold"], sw=2.2)
    cv.line(px(ridge), py(fp32_peak), px(ai_max), py(fp32_peak), stroke=PAL["cold"], sw=2.2)
    cv.line(px(ridge), y0, px(ridge), y1, stroke="#2d3a52", sw=1, dash="4 4")
    cv.text(px(ridge) + 8, y1 - 14, f"ridge {ridge:.1f} FLOP/B", size=10, fill=PAL["cold"], mono=True, anchor="start")
    cv.text(px(5.2), py(5.2 * dram_bw) + 22, "410 GB/s DRAM roof", size=11, fill=PAL["cold"], weight=600, mono=True)
    cv.text(px(92), py(fp32_peak) - 10, "14.7 TFLOP/s FP32", size=11, fill=PAL["cold"], weight=600, mono=True, anchor="end")

    # Warm SLC effective line (~900 GB/s illustrative warm cache band)
    slc_bw = 900.0
    slc_ridge = fp32_peak / slc_bw
    cv.line(px(ai_min), py(ai_min * slc_bw), px(slc_ridge), py(fp32_peak), stroke=PAL["warm"], sw=1.2, dash="5 4")
    cv.text(px(1.8), py(1.8 * slc_bw) - 18, "36 MB SLC warm band", size=10, fill=PAL["warm"], mono=True, anchor="end")

    # Exact workload points computed from NEON cold timings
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
         kimi_flops / (NEON["kimi_k16_n128"]["cold"][1] * 1e3), "1.51x cold", "132 -> 199 GB/s (1-pass)"),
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

    for tag, name, ai, gf_old, gf_new, gain, why in pts:
        x = px(ai)
        yo, yn = py(gf_old), py(gf_new)
        cv.line(x, yo, x, yn + 7, stroke=PAL["good"], sw=2.2)
        cv.poly([(x, yn + 2), (x - 5, yn + 11), (x + 5, yn + 11)], PAL["good"])
        cv.circle(x, yo, 5, fill=PAL["card"], stroke=PAL["mid"], sw=1.8)
        cv.circle(x, yn, 6, fill=PAL["good"], stroke=PAL["lit"], sw=1.2)
        marker(cv, x + 16, yn - 6, tag)

    # right legend cards
    rx = 806
    cv.text(rx, 132, "DRAM-COLD TRAJECTORIES", size=11, fill=PAL["muted"], mono=True, track=0.8)
    cy = 152
    for tag, name, ai, gf_old, gf_new, gain, why in pts:
        cv.rect(rx, cy, 350, 82, fill="#161616", stroke=PAL["edge"], rx=10)
        marker(cv, rx + 20, cy + 22, tag)
        cv.text(rx + 38, cy + 26, name, size=13, fill=PAL["strong"], weight=600)
        cv.text(rx + 334, cy + 26, gain, size=12, fill=PAL["good"], weight=700, mono=True, anchor="end")
        cv.text(rx + 20, cy + 48, f"AI {ai:.1f} FLOP/B: {gf_old / 1e3:.2f} -> {gf_new / 1e3:.2f} TFLOP/s",
                size=11, fill=PAL["text"], mono=True)
        cv.text(rx + 20, cy + 67, why, size=11, fill=PAL["muted"])
        cy += 94
    return cv.render()


# --------------------------------------------------------------------------- figure 6: agent loop
def build_agent_loop() -> str:
    cv = Canvas(
        1200, 340,
        "How mlx-kda keeps kernel coding agents honest",
        "Six-stage loop: task contract, clang++ Metal probe without Xcode, 5-gate anti-cheat verifier, "
        ">=192 MiB DRAM-cold ring profiler, cross-model Gemini 4 Neon audit, and upstream mlx-lm patch plus HF export.",
    )
    cv.card()
    cv.text(48, 56, "How the agent loop prevents fake speedups", size=22, fill=PAL["lit"], weight=700)
    cv.text(48, 82, "A candidate that fails any gate never gets timed, and no branch merges without an independent model audit.",
            size=13, fill=PAL["text"])

    steps = [
        ("01 CONTRACT", "Task + oracle", "Verbatim mlx-lm baseline,", "FP32 oracle, unseen holdouts", PAL["mid"]),
        ("02 PROBE", "No-Xcode Metal", "clang++ _metal_ext.mm,", "GPU timestamps & IOKit cores", PAL["hi"]),
        ("03 VERIFY", "5 anti-cheat gates", "Accuracy, strided, canary,", "-inf/NaN, determinism", PAL["good"]),
        ("04 PROFILE", ">=192 MiB ring", "Separates 36 MB SLC warm", "mirage from real DRAM cold", PAL["cold"]),
        ("05 AUDIT", "2nd-model review", "Opus/Fable writes MSL;", "Neon tries to break it", PAL["warm"]),
        ("06 SHIP", "Upstream + HF", "patch -p1 for mlx-lm and", "build/mlx-metal/ package", PAL["good"]),
    ]
    bx, bw, gap = 44, 174, 14
    for i, (step, title, l1, l2, col) in enumerate(steps):
        x = bx + i * (bw + gap)
        cv.rect(x, 114, bw, 152, fill="#161616", stroke=PAL["edge"], rx=12)
        cv.rect(x, 114, bw, 4, fill=col, rx=2)
        cv.text(x + 14, 142, step, size=10, fill=col, weight=700, mono=True, track=0.8)
        cv.text(x + 14, 172, title, size=15, fill=PAL["strong"], weight=600)
        cv.text(x + 14, 204, l1, size=11, fill=PAL["text"])
        cv.text(x + 14, 224, l2, size=11, fill=PAL["text"])
        if i < len(steps) - 1:
            ax = x + bw + 2
            cv.line(ax, 190, ax + gap - 4, 190, stroke=PAL["mid"], sw=1.5)
    cv.text(48, 302, "Skills in skills/metal-profile-skill and skills/mlx-kernel-wiki teach Claude Code, Codex and Antigravity this exact loop.",
            size=12, fill=PAL["muted"])
    return cv.render()


# --------------------------------------------------------------------------- figure 7: cli demo
def build_cli_demo() -> str:
    cv = Canvas(
        1120, 446,
        "mlx-kda terminal session on Apple M4 Max",
        "Terminal session running mlx-kda hardware, verify and profile on DeepSeek-V4.1 sinkhorn: "
        "32-core M4 Max detected without Xcode, 5 of 5 verification gates passed, and 31.26x DRAM-cold speedup.",
    )
    # Outer window shadow/frame
    cv.rect(0, 0, cv.w, cv.h, fill="#090b0e", rx=16)
    cv.rect(2, 2, cv.w - 4, cv.h - 4, fill="#0e1116", stroke="#262c36", rx=15, sw=1.5)
    # Title bar
    cv.rect(2, 2, cv.w - 4, 38, fill="#161b22", rx=14)
    cv.rect(2, 24, cv.w - 4, 16, fill="#161b22")
    cv.line(2, 40, cv.w - 2, 40, stroke="#262c36", sw=1)
    cv.circle(24, 21, 6, fill="#ff5f56")
    cv.circle(44, 21, 6, fill="#ffbd2e")
    cv.circle(64, 21, 6, fill="#27c93f")
    cv.text(560, 25, "ghostty -- mlx-kda -- Apple M4 Max (applegpu_g16s)", size=12, fill="#8b949e", mono=True, anchor="middle")

    lines = [
        ("$ ", "#6be0a0", "uv run mlx-kda hardware --overhead", "#f0f6fc"),
        ("  chip          ", "#8b949e", "Apple M4 Max (32-core GPU, 36 GB unified, 36 MB SLC, 410 GB/s DRAM)", "#d2a8ff"),
        ("  metal probe   ", "#8b949e", "_metal_ext.mm via clang++ (no Xcode) | GPU floor 2.50 us | counter 2.54 us", "#c9d1d9"),
        ("", "#8b949e", "", "#c9d1d9"),
        ("$ ", "#6be0a0", "uv run mlx-kda verify examples/deepseek_v41_sinkhorn", "#f0f6fc"),
        ("  [PASS] ", "#6be0a0", "gate 1/5 accuracy        max_abs_err = 2.10e-07 <= 5.00e-05 (unseen seeds + holdouts)", "#c9d1d9"),
        ("  [PASS] ", "#6be0a0", "gate 2/5 strided         transposed & non-contiguous views match FP32 oracle", "#c9d1d9"),
        ("  [PASS] ", "#6be0a0", "gate 3/5 canary          NaN guard pages before & after buffers untouched", "#c9d1d9"),
        ("  [PASS] ", "#6be0a0", "gate 4/5 special_values  zeros, subnormals, huge magnitudes, -inf clean", "#c9d1d9"),
        ("  [PASS] ", "#6be0a0", "gate 5/5 determinism     bitwise identical across repeated Metal dispatches", "#c9d1d9"),
        ("", "#8b949e", "", "#c9d1d9"),
        ("$ ", "#6be0a0", "uv run mlx-kda profile examples/deepseek_v41_sinkhorn --workload HC4_N16384_IT20", "#f0f6fc"),
        ("  SLC-warm  (same buffer)     ", "#f2a65a", "stock 208.47 us  ->  ours  6.68 us   31.23x", "#f0f6fc"),
        ("  DRAM-cold (>=192 MiB ring)  ", "#6b9bff", "stock 214.19 us  ->  ours  6.85 us   31.26x  [306 GB/s eff, 75% DRAM roof]", "#6be0a0"),
    ]

    y = 72
    for prefix, pcol, body, bcol in lines:
        if prefix or body:
            x = 28
            if prefix:
                cv.text(x, y, prefix, size=13, fill=pcol, weight=700, mono=True, check=False)
                x += len(prefix) * 7.95
            if body:
                cv.text(x, y, body, size=13, fill=bcol, weight=500 if prefix == "$ " else 400, mono=True, check=False)
        y += 26
    return cv.render()


# --------------------------------------------------------------------------- main
FIGURES = {
    "logo.svg": build_logo,
    "cli-demo.svg": build_cli_demo,
    "hero-agx-bench.svg": build_hero,
    "m4max-roofline.svg": build_roofline,
    "agent-loop.svg": build_agent_loop,
    "frontier-speedups.svg": build_speedups,
    "slc-and-sabotage-catches.svg": build_traps,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if any asset differs from a fresh build")
    args = ap.parse_args(argv)
    ASSETS.mkdir(exist_ok=True)
    stale = []
    for name, fn in FIGURES.items():
        svg = fn()
        ET.fromstring(svg)  # must be well-formed XML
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
