"""Turn bench.py output in ``bench_log_fable.txt`` into the markdown tables of NOTES_fable.md.

    .venv/bin/python examples/deepseek_v41_sinkhorn/candidates/table_fable.py            # all runs combined
    .venv/bin/python examples/deepseek_v41_sinkhorn/candidates/table_fable.py --run 2    # one run

A run starts at a ``===== run N: ...`` header line (other ``=====`` sections,
such as the layout sweeps, are skipped). With several runs, each cell shows
the smallest ``min`` and the median of the per-run ``med`` values.
No GPU work happens here; it only parses text.
"""

from __future__ import annotations

import argparse
import os
import re
import statistics
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROW = re.compile(
    r"^(\S+)\s+(warm|cold)\s+(\S+)\s+min\s+([\d.]+)\s+med\s+([\d.]+)\s+us\s+.*"
    r"err=([\d.e+-]+)\s+\(([\d.]+) tol\)"
)
HEADER = re.compile(r"^===== run (\d+):")


def parse(path: str, runs: set[int] | None, tag: str | None):
    """Return {(workload, mode, impl): [(min, med, err, err_tol, run), ...]} in file order."""
    data = defaultdict(list)
    order_wl: list[str] = []
    order_impl: list[str] = []
    run = 0
    keep = False
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            h = HEADER.match(line)
            if h:
                run = int(h.group(1))
                keep = (runs is None or run in runs) and (tag is None or tag in line)
                continue
            if line.startswith("====="):  # any other section (sweeps) is not a bench run
                keep = False
                continue
            m = ROW.match(line)
            if not m or not keep:
                continue
            wl, mode, impl = m.group(1), m.group(2), m.group(3)
            if wl not in order_wl:
                order_wl.append(wl)
            if impl not in order_impl:
                order_impl.append(impl)
            data[(wl, mode, impl)].append(
                (float(m.group(4)), float(m.group(5)), float(m.group(6)), float(m.group(7)), run)
            )
    return data, order_wl, order_impl


def fmt(x: float) -> str:
    return f"{x:.1f}" if x < 100 else f"{x:.0f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=os.path.join(HERE, "bench_log_fable.txt"))
    ap.add_argument("--run", type=int, nargs="*", default=None)
    ap.add_argument("--tag", default=None, help="only runs whose header contains this text")
    ap.add_argument("--impls", nargs="*", default=None)
    args = ap.parse_args()
    data, wls, impls = parse(args.log, set(args.run) if args.run else None, args.tag)
    if args.impls:
        impls = [i for i in impls if i in args.impls]

    def cell(wl, mode, impl):
        rows = data.get((wl, mode, impl))
        if not rows:
            return None
        return min(r[0] for r in rows), statistics.median(r[1] for r in rows)

    for mode in ("warm", "cold"):
        print(f"\n#### {mode} (microseconds per call, min / median)\n")
        print("| workload | " + " | ".join(impls) + " |")
        print("|---|" + "---:|" * len(impls))
        for wl in wls:
            cells = []
            for impl in impls:
                c = cell(wl, mode, impl)
                cells.append("n/a" if c is None else f"{fmt(c[0])} / {fmt(c[1])}")
            print(f"| {wl} | " + " | ".join(cells) + " |")

    for mode in ("warm", "cold"):
        print(f"\n#### {mode} speedup over baseline (baseline min / candidate min)\n")
        cands = [i for i in impls if i != "baseline"]
        print("| workload | " + " | ".join(cands) + " |")
        print("|---|" + "---:|" * len(cands))
        for wl in wls:
            b = cell(wl, mode, "baseline")
            cells = []
            for impl in cands:
                c = cell(wl, mode, impl)
                cells.append("n/a" if c is None or b is None else f"{b[0] / c[0]:.2f}x")
            print(f"| {wl} | " + " | ".join(cells) + " |")

    print("\n#### per run: rows where a candidate is slower than baseline, and its worst row\n")
    print("| run | impl | rows | slower by min | slower by median | worst min speedup | worst median speedup |")
    print("|---|---|---:|---:|---:|---|---|")
    run_ids = sorted({r[4] for rows in data.values() for r in rows})
    for run in run_ids:
        for impl in impls:
            if impl == "baseline":
                continue
            sp = []
            for wl in wls:
                for mode in ("warm", "cold"):
                    b = [r for r in data.get((wl, mode, "baseline"), []) if r[4] == run]
                    c = [r for r in data.get((wl, mode, impl), []) if r[4] == run]
                    if b and c:
                        sp.append((b[0][0] / c[0][0], b[0][1] / c[0][1], f"{wl} {mode}"))
            if not sp:
                continue
            wmin = min(sp)
            wmed = min(sp, key=lambda t: t[1])
            print(
                f"| {run} | {impl} | {len(sp)} | {sum(1 for x in sp if x[0] < 1.0)} | "
                f"{sum(1 for x in sp if x[1] < 1.0)} | {wmin[0]:.2f}x ({wmin[2]}) | "
                f"{wmed[1]:.2f}x ({wmed[2]}) |"
            )

    print("\n#### accuracy against the FP32 oracle (worst case over all workloads)\n")
    print("| impl | max abs error | max error / tolerance | workload of the worst case |")
    print("|---|---:|---:|---|")
    for impl in impls:
        worst = (0.0, -1.0, "")
        for wl in wls:
            for mode in ("warm", "cold"):
                for r in data.get((wl, mode, impl), []):
                    if r[3] > worst[1] or (r[3] == worst[1] and r[2] > worst[0]):
                        worst = (r[2], r[3], wl)
        print(f"| {impl} | {worst[0]:.1e} | {worst[1]:.2f} | {worst[2]} |")


if __name__ == "__main__":
    main()
