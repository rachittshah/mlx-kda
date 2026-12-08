"""Benchmark the upstream sinkhorn kernel against candidates, SLC-warm and DRAM-cold.

Usage (from the repo root):

    python examples/deepseek_v41_sinkhorn/bench.py                    # baseline + kernels.py
    python examples/deepseek_v41_sinkhorn/bench.py --candidates       # also every candidates/c*.py
    python examples/deepseek_v41_sinkhorn/bench.py --only c2_simd --workloads HC4_ HC16_N16384
    python examples/deepseek_v41_sinkhorn/bench.py --csv benchmark.csv

Each candidate module in ``candidates/`` must define ``NAME`` (str) and
``sinkhorn(comb, iters, eps) -> mx.array`` (positional; float32 output).
"""

from __future__ import annotations

import argparse
import csv
import glob
import importlib.util
import math
import os
import sys

import mlx.core as mx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from deepseek_v41_sinkhorn import baseline, kernels, task  # noqa: E402
from deepseek_v41_sinkhorn.timing import COLD_RING_BYTES, ring_size, time_many  # noqa: E402

PEAK_GBS = 410.0  # M4 Max 32-core GPU (36 GB) unified memory, nominal
ATOL, RTOL = 1e-5, 1e-4


def load_candidates(only: list[str] | None = None) -> dict:
    impls = {}
    for path in sorted(glob.glob(os.path.join(HERE, "candidates", "c*.py"))):
        name = os.path.splitext(os.path.basename(path))[0]
        spec = importlib.util.spec_from_file_location(f"sinkhorn_cand_{name}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        key = getattr(mod, "NAME", name)
        if only and key not in only and name not in only:
            continue
        impls[key] = mod.sinkhorn
    return impls


def max_err(out: mx.array, ref: mx.array) -> tuple[float, float]:
    diff = mx.abs(out.astype(mx.float32) - ref)
    tol = ATOL + RTOL * mx.abs(ref)
    return float(diff.max().item()), float((diff / tol).max().item())


def run(impl_names, impls, workloads, modes, writer=None):
    for wl in workloads:
        p = wl.params
        comb, iters, eps = task.make_inputs(p, seed=0)
        ref = baseline.reference_sinkhorn(comb, iters, eps)
        bytes_min = task.estimate_bytes(p)
        out_bytes = comb.nbytes
        errs = {}
        for name in impl_names:
            out = impls[name](comb, iters, eps)
            mx.eval(out)
            errs[name] = max_err(out, ref)
        for mode in modes:
            cold = mode == "cold"
            n_sets = ring_size(comb.nbytes, cold)
            if cold:
                HC, N = int(p["HC"]), int(p["N"])
                if n_sets * comb.nbytes >= COLD_RING_BYTES:
                    big = mx.softmax(mx.random.normal((n_sets, N, HC, HC)) * 2.0, axis=-1) + task.HC_EPS
                    sets = [(big[s], iters, eps) for s in range(n_sets)]
                    mx.eval(big)
                else:
                    # Pad stride between small-N slices so the backing buffer still exceeds 192 MiB.
                    slot_elems = math.ceil(COLD_RING_BYTES / 4 / n_sets)
                    mat_elems = N * HC * HC
                    big = mx.random.uniform(low=0.01, high=1.0, shape=(n_sets, slot_elems), dtype=mx.float32)
                    sets = [(big[s, :mat_elems].reshape(N, HC, HC), iters, eps) for s in range(n_sets)]
                    mx.eval(big)
            else:
                sets = [(comb, iters, eps)]
            res = time_many({n: impls[n] for n in impl_names}, sets, out_bytes)
            base_min, base_med = res.get("baseline", (float("nan"), float("nan")))
            for name in impl_names:
                us, us_med = res[name]
                gbs = bytes_min / (us * 1e-6) / 1e9
                speed = base_min / us
                speed_med = base_med / us_med
                e_abs, e_tol = errs[name]
                row = {
                    "kernel": "deepseek_v41_sinkhorn",
                    "impl": name,
                    "workload": wl.name,
                    "holdout": int(wl.is_holdout),
                    "mode": mode,
                    "us_min": round(us, 2),
                    "us_median": round(us_med, 2),
                    "gbs_min_traffic": round(gbs, 1),
                    "pct_peak_bw": round(100 * gbs / PEAK_GBS, 1),
                    "speedup_min": round(speed, 3),
                    "speedup_median": round(speed_med, 3),
                    "max_abs_err_vs_fp32": f"{e_abs:.3e}",
                    "max_err_over_tol": round(e_tol, 3),
                }
                print(
                    f"{wl.name:20s} {mode:4s} {name:20s} min {us:9.2f} med {us_med:9.2f} us "
                    f"{gbs:6.1f} GB/s x{speed:6.2f} (med x{speed_med:6.2f}) "
                    f"err={e_abs:.1e} ({e_tol:.2f} tol)",
                    flush=True,
                )
                if writer:
                    writer.writerow(row)
            del sets
            mx.clear_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--workloads", nargs="*", default=None, help="name prefixes")
    ap.add_argument("--modes", nargs="*", default=["warm", "cold"])
    ap.add_argument("--csv", default=None)
    ap.add_argument("--no-kernels", action="store_true", help="skip kernels.py")
    args = ap.parse_args()

    impls = {"baseline": baseline.baseline_sinkhorn}
    if not args.no_kernels:
        impls["kernels.py"] = kernels.sinkhorn_positional
    if args.candidates or args.only:
        impls.update(load_candidates(args.only))
    names = list(impls)

    wls = task.WORKLOADS
    if args.workloads:
        wls = [w for w in wls if any(w.name.startswith(pre) for pre in args.workloads)]

    writer = None
    fh = None
    if args.csv:
        new = not os.path.exists(args.csv)
        fh = open(args.csv, "a", newline="", encoding="utf-8")
        fields = [
            "kernel", "impl", "workload", "holdout", "mode", "us_min", "us_median",
            "gbs_min_traffic", "pct_peak_bw", "speedup_min", "speedup_median",
            "max_abs_err_vs_fp32", "max_err_over_tol",
        ]
        writer = csv.DictWriter(fh, fieldnames=fields)
        if new:
            writer.writeheader()
    try:
        run(names, impls, wls, args.modes, writer)
    finally:
        if fh:
            fh.close()


if __name__ == "__main__":
    main()
