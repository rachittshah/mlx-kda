"""Benchmark the upstream kernel against candidates on SLC-warm and DRAM-cold inputs.

Usage (from the repo root):

    python examples/kimi_k3_attn_res/bench.py                      # baseline + kernels.py
    python examples/kimi_k3_attn_res/bench.py --candidates         # also every candidates/c*.py
    python examples/kimi_k3_attn_res/bench.py --only c2_regcache --workloads K8_N1 K16_N512
    python examples/kimi_k3_attn_res/bench.py --csv benchmark.csv

Each candidate module in ``candidates/`` must define ``NAME`` (str) and
``combine(raw, inv_rms, partial_sum, w_eff, eps) -> mx.array``.
"""

from __future__ import annotations

import argparse
import csv
import glob
import importlib.util
import os
import sys

import mlx.core as mx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from kimi_k3_attn_res import baseline, kernels, task  # noqa: E402
from kimi_k3_attn_res.timing import ring_size, time_many  # noqa: E402

PEAK_GBS = 410.0  # M4 Max 32-core GPU (36 GB) unified memory, nominal


def load_candidates(only: list[str] | None = None) -> dict:
    impls = {}
    for path in sorted(glob.glob(os.path.join(HERE, "candidates", "c*.py"))):
        name = os.path.splitext(os.path.basename(path))[0]
        spec = importlib.util.spec_from_file_location(f"kimi_cand_{name}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        key = getattr(mod, "NAME", name)
        if only and key not in only and name not in only:
            continue
        impls[key] = mod.combine
    return impls


def max_err(out: mx.array, ref: mx.array) -> tuple[float, float]:
    atol, rtol = task.tolerance(out.dtype)
    o = out.astype(mx.float32)
    diff = mx.abs(o - ref)
    tol = atol + rtol * mx.abs(ref)
    return float(diff.max().item()), float((diff / tol).max().item())


def run(impl_names, impls, workloads, modes, writer=None):
    for wl in workloads:
        p = wl.params
        base_inputs = task.make_inputs(p, seed=0)
        ref = baseline.reference_attn_res_combine(*base_inputs)
        bytes_min = task.estimate_bytes(p)
        out_bytes = int(p["N"]) * int(p["D"]) * base_inputs[2].itemsize
        set_bytes = base_inputs[0].nbytes + base_inputs[2].nbytes
        errs = {}
        for name in impl_names:
            out = impls[name](*base_inputs)
            mx.eval(out)
            errs[name] = max_err(out, ref)
        for mode in modes:
            cold = mode == "cold"
            n_sets = ring_size(set_bytes, cold)
            if cold:
                # One big allocation per tensor, sliced into contiguous views.
                K, N, D = int(p["K"]), int(p["N"]), int(p["D"])
                big_raw = mx.random.normal((n_sets, K, N, D)).astype(base_inputs[0].dtype)
                big_par = mx.random.normal((n_sets, N, D)).astype(base_inputs[2].dtype)
                sets = [
                    (big_raw[s], base_inputs[1], big_par[s], base_inputs[3], base_inputs[4])
                    for s in range(n_sets)
                ]
                mx.eval([s[0] for s in sets] + [s[2] for s in sets])
            else:
                sets = [base_inputs]
            res = time_many({n: impls[n] for n in impl_names}, sets, out_bytes)
            base_min, base_med = res.get("baseline", (float("nan"), float("nan")))
            for name in impl_names:
                us, us_med = res[name]
                gbs = bytes_min / (us * 1e-6) / 1e9
                speed = base_min / us
                speed_med = base_med / us_med
                e_abs, e_tol = errs[name]
                row = {
                    "kernel": "kimi_k3_attn_res",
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
                    f"{wl.name:26s} {mode:4s} {name:20s} min {us:8.2f} med {us_med:8.2f} us "
                    f"{gbs:6.1f} GB/s x{speed:5.2f} (med x{speed_med:5.2f}) "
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

    impls = {"baseline": baseline.baseline_attn_res_combine}
    if not args.no_kernels:
        impls["kernels.py"] = kernels.attn_res_combine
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
