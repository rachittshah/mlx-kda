"""Correctness-only check of every candidate against the FP32 oracle (no timing).

bench.py checks each candidate once per workload on an unsliced float32
[N, HC, HC] input. This script also covers what bench.py does not:

* every workload with two seeds,
* N around simdgroup and threadgroup boundaries (1, 31, 33, 255, 257, ...),
* extra leading batch dimensions and a bare [HC, HC] input,
* fp16 and bf16 inputs (read into float),
* inputs that are views at an offset into a larger buffer, including an
  offset that is not a multiple of 16 bytes (float4 alignment),
* views that are not row contiguous (transposed, strided, broadcast),
* odd HC (1, 3, 5, 6, 12) and HC = 64 for the fallback path,
* the size and iteration grid of ``../test_sinkhorn.py`` (HC 2 to 32, N 1 to
  257, iters 1 to 20, same seeds),
* the special cases of ``../test_sinkhorn.py`` (which tests ``kernels.py``),
  applied to every candidate: a 2e-6 absolute bound on peaked inputs, 50
  iterations ending doubly stochastic, agreement with the upstream kernel at
  atol 1e-6 and rtol 1e-5, empty input, ``iters=0`` and a CPU default device.

Usage (from the repo root):

    .venv/bin/python examples/deepseek_v41_sinkhorn/candidates/verify_fable.py [--only c4_adaptive]

Exit code 1 if any case is outside the bench tolerance (atol 1e-5, rtol 1e-4).

``--first-call`` instead prints how long the first call of each
implementation takes in this fresh process (Metal compile plus one launch)
for a few shapes, next to the baseline. It is a one-off cost per
(kernel, HC, ITERS) and is not part of bench.py.
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import os
import sys
import time

import mlx.core as mx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import baseline  # noqa: E402
import task  # noqa: E402
from mlx_kda.lock import gpu_benchmark_lock  # noqa: E402

ATOL, RTOL = 1e-5, 1e-4


def load(only):
    impls = {}
    for path in sorted(glob.glob(os.path.join(HERE, "c*.py"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        spec = importlib.util.spec_from_file_location(f"sinkhorn_verify_{stem}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        key = getattr(mod, "NAME", stem)
        if only and key not in only and stem not in only:
            continue
        impls[key] = mod.sinkhorn
    return impls


def make(hc, shape_prefix, seed, dtype=mx.float32):
    logits = mx.random.normal((*shape_prefix, hc, hc), key=mx.random.key(seed)) * 2.0
    comb = (mx.softmax(logits, axis=-1) + task.HC_EPS).astype(dtype)
    mx.eval(comb)
    return comb


def cases():
    eps = mx.array([task.HC_EPS], dtype=mx.float32)
    for wl in task.WORKLOADS:
        for seed in (0, 1):
            comb, iters, e = task.make_inputs(wl.params, seed=seed)
            yield f"{wl.name} seed{seed}", comb, iters, e
    edge_n = (1, 2, 3, 7, 8, 9, 31, 32, 33, 63, 64, 65, 127, 129, 255, 256, 257, 1000, 4097)
    for hc in (4, 8, 16, 32):
        for n in edge_n:
            if hc == 32 and n > 300:
                continue
            for iters in (1, 2, 7):
                yield f"HC{hc} N{n} IT{iters}", make(hc, (n,), n + iters), iters, eps
    # The grid of ../test_sinkhorn.py::test_sizes_and_iterations, same seeds.
    for hc in (2, 3, 4, 5, 6, 8, 12, 16, 32):
        for n in (1, 7, 33, 257):
            for iters in (1, 2, 7, 20):
                yield f"grid HC{hc} N{n} IT{iters}", make(hc, (n,), hc * 100 + n + iters), iters, eps
    for hc in (1, 2, 3, 5, 6, 12, 64):
        for n in (1, 5, 300):
            if hc == 64 and n > 5:
                continue
            yield f"HC{hc} N{n} IT3 (fallback)", make(hc, (n,), n), 3, eps
    for hc in (4, 8, 16, 32, 6):
        yield f"HC{hc} batch dims (2,3,5)", make(hc, (2, 3, 5), 11), 4, eps
        yield f"HC{hc} bare matrix", make(hc, (), 12), 4, eps
        yield f"HC{hc} fp16 N37", make(hc, (37,), 13, mx.float16), 4, eps
        yield f"HC{hc} bf16 N37", make(hc, (37,), 14, mx.bfloat16), 4, eps
        big = make(hc, (5, 41), 15)
        yield f"HC{hc} view big[3] (offset)", big[3], 4, eps
        # A view whose data starts 4 bytes into the buffer: not 16-byte aligned.
        flat = mx.concatenate([mx.zeros((1,)), make(hc, (19,), 16).reshape(-1)])
        mx.eval(flat)
        yield f"HC{hc} view at +4 bytes", flat[1:].reshape(19, hc, hc), 4, eps
        # A strided, not row contiguous view (each matrix transposed, lazily).
        yield f"HC{hc} transposed view", mx.swapaxes(make(hc, (23,), 17), -1, -2), 4, eps
        yield f"HC{hc} strided view [::2]", make(hc, (46,), 18)[::2], 4, eps
        yield f"HC{hc} broadcast view", mx.broadcast_to(make(hc, (1,), 19), (5, hc, hc)), 5, eps


def special_checks(fn) -> tuple[list[str], str]:
    """The non-oracle cases of ../test_sinkhorn.py. Returns (failures, one info line)."""
    eps = mx.array([task.HC_EPS], dtype=mx.float32)
    bad: list[str] = []

    def comb_of(shape, seed, scale=2.0):
        logits = mx.random.normal(shape, key=mx.random.key(seed)) * scale
        return mx.softmax(logits, axis=-1) + task.HC_EPS

    comb = comb_of((4096, 4, 4), 31, 4.0)
    err = mx.abs(fn(comb, 20, eps) - baseline.reference_sinkhorn(comb, 20, eps)).max().item()
    if not err < 2e-6:
        bad.append(f"peaked inputs: max abs err {err:.2e} is not below 2e-6")
    info = f"peaked inputs err {err:.2e}"

    comb = comb_of((128, 4, 4), 41)
    out, ref = fn(comb, 50, eps), baseline.reference_sinkhorn(comb, 50, eps)
    if bool(mx.any(mx.isnan(out)).item()):
        bad.append("50 iterations: NaN in the output")
    if not mx.allclose(out.sum(axis=-2), mx.ones((128, 4)), atol=1e-4).item():
        bad.append("50 iterations: column sums are not 1 within 1e-4")
    # test_sinkhorn.py asks for row sums within 1e-3 of 1 here. The FP32 oracle
    # and the upstream kernel are off by 1.12e-3 on this input (one matrix
    # converges slowly), so that assertion fails for every implementation.
    # Hold candidates to the oracle's row sums instead.
    if not mx.allclose(out.sum(axis=-1), ref.sum(axis=-1), atol=1e-5, rtol=0.0).item():
        bad.append("50 iterations: row sums differ from the oracle's by more than 1e-5")
    info += (
        f"; 50 iterations: err vs oracle {mx.abs(out - ref).max().item():.2e}, "
        f"max |row sum - 1| {mx.abs(out.sum(axis=-1) - 1).max().item():.2e} "
        f"(oracle {mx.abs(ref.sum(axis=-1) - 1).max().item():.2e})"
    )

    comb = comb_of((1000, 8, 8), 51)
    if not mx.allclose(
        fn(comb, 10, eps), baseline.baseline_sinkhorn(comb, 10, eps), atol=1e-6, rtol=1e-5
    ).item():
        bad.append("does not agree with the upstream kernel at atol 1e-6, rtol 1e-5")

    out = fn(mx.zeros((0, 4, 4), dtype=mx.float32), 5, eps)
    if out.shape != (0, 4, 4):
        bad.append(f"empty input: shape {out.shape}")

    comb = comb_of((3, 4, 4), 61)
    out, ref = fn(comb, 0, eps), baseline.reference_sinkhorn(comb, 0, eps)
    if out.dtype != mx.float32 or not mx.allclose(out, ref, atol=ATOL, rtol=RTOL).item():
        bad.append("iters=0 does not match upstream's single column pass")

    comb = comb_of((10, 4, 4), 71)
    mx.eval(comb)
    ref = baseline.reference_sinkhorn(comb, 20, eps)
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        out = fn(comb, 20, eps)
        mx.eval(out)
    finally:
        mx.set_default_device(prev)
    if out.dtype != mx.float32 or not mx.allclose(out, ref, atol=1e-6, rtol=1e-6).item():
        bad.append("CPU default device: fallback does not match the oracle at 1e-6")
    return bad, info


def first_call(impls) -> int:
    impls = {"baseline": baseline.baseline_sinkhorn, **impls}
    shapes = [(4, 1024, 20), (8, 1024, 10), (16, 1024, 10), (32, 129, 4), (6, 300, 3)]
    print("first call in a fresh process, milliseconds (compile + one launch)")
    print(f"{'impl':22s}" + "".join(f"HC{hc}_IT{it:<6d}" for hc, _, it in shapes))
    with gpu_benchmark_lock():
        rows = {name: [] for name in impls}
        for hc, n, iters in shapes:
            comb, it, eps = task.make_inputs({"HC": hc, "N": n, "ITERS": iters}, seed=0)
            for name, fn in impls.items():
                t0 = time.perf_counter()
                mx.eval(fn(comb, it, eps))
                rows[name].append((time.perf_counter() - t0) * 1e3)
    for name, vals in rows.items():
        print(f"{name:22s}" + "".join(f"{v:<11.1f}" for v in vals))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--first-call", action="store_true", help="print first-call latency and exit")
    args = ap.parse_args()
    impls = load(args.only)
    if args.first_call:
        return first_call(impls)
    impls = {"baseline": baseline.baseline_sinkhorn, **impls}  # upstream, for reference
    worst = {name: (0.0, 0.0, "") for name in impls}
    fails = 0
    count = 0
    with gpu_benchmark_lock():  # not timed, but keep off the GPU while others measure
        for label, comb, iters, eps in cases():
            ref = baseline.reference_sinkhorn(comb, iters, eps)
            count += 1
            for name, fn in impls.items():
                out = fn(comb, iters, eps)
                mx.eval(out)
                ok_meta = out.shape == comb.shape and out.dtype == mx.float32
                diff = mx.abs(out.astype(mx.float32) - ref)
                e_abs = float(diff.max().item())
                e_tol = float((diff / (ATOL + RTOL * mx.abs(ref))).max().item())
                bad = (not ok_meta) or not (e_tol < 1.0)
                if bad:
                    fails += 1
                if bad or args.verbose:
                    print(
                        f"{'FAIL' if bad else 'ok  '} {name:20s} {label:32s} "
                        f"shape={out.shape} dtype={out.dtype} err={e_abs:.2e} ({e_tol:.3f} tol)"
                    )
                if e_tol > worst[name][1] or e_tol != e_tol:
                    worst[name] = (e_abs, e_tol, label)
        special = {name: special_checks(fn) for name, fn in impls.items()}
    for name, (e_abs, e_tol, label) in worst.items():
        print(f"{name:20s} worst err/tol {e_tol:.4f} (abs {e_abs:.2e}) at {label}")
    for name, (msgs, info) in special.items():
        print(f"{name:20s} special: {info}")
        for msg in msgs:
            fails += 1
            print(f"FAIL {name:20s} special: {msg}")
    print(f"{count} oracle cases + 7 special checks x {len(impls)} implementations, {fails} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
