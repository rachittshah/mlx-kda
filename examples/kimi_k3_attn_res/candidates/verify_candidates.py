"""Correctness sweep for every candidate in this folder against the FP32 oracle.

Usage (from the repo root):

    .venv/bin/python examples/kimi_k3_attn_res/candidates/verify_candidates.py [names...]

Covers task.WORKLOADS (seed 1) plus the extra shapes from test_attn_res.py
(K=1, odd D, D < vector width, multi-dim batch, K past the register budget,
D=16384), large N, strided views, a near one-hot softmax with zero partial,
and views whose data pointer is not 16-byte aligned. This file only checks
numbers; it does no timing.
"""

from __future__ import annotations

import glob
import importlib.util
import os
import sys

import mlx.core as mx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import baseline  # noqa: E402
import task  # noqa: E402


def load(names):
    mods = {}
    for path in sorted(glob.glob(os.path.join(HERE, "c*.py"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        spec = importlib.util.spec_from_file_location(f"kimi_verify_{stem}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if names and mod.NAME not in names and stem not in names:
            continue
        mods[mod.NAME] = mod.combine
    return mods


def _inputs(K, batch, D, dtype, seed=0, w_scale=2.0):
    k1, k2, k3 = mx.random.split(mx.random.key(seed), 3)
    raw = (mx.random.normal((K, *batch, D), key=k1) * 1.3).astype(dtype)
    partial = mx.random.normal((*batch, D), key=k2).astype(dtype)
    w_eff = mx.random.normal((D,), key=k3) * (w_scale / D**0.5)
    rf = raw.astype(mx.float32)
    inv_rms = mx.rsqrt((rf * rf).mean(axis=-1) + task.EPS)
    return raw, inv_rms, partial, w_eff, task.EPS


def cases():
    for wl in task.WORKLOADS:
        yield wl.name, task.make_inputs(wl.params, seed=1)
    for dt in (mx.bfloat16, mx.float16, mx.float32):
        tag = str(dt).split(".")[-1]
        for K, batch, D in [
            (1, (1,), 4096), (2, (3,), 8), (5, (7,), 1000), (8, (2, 3), 4096),
            (16, (1, 1), 7168), (6, (37,), 4100), (4, (5,), 13), (12, (9,), 2051),
            (20, (2,), 7168), (8, (1,), 16384), (24, (3,), 7168), (32, (2,), 4096),
            (3, (2,), 1), (8, (2048,), 4096), (16, (4, 64), 7168), (6, (5,), 4098),
        ]:
            yield f"K{K}_b{batch}_D{D}_{tag}", _inputs(K, batch, D, dt, seed=K * 7 + D)
    # strided views (copied by metal_kernel's ensure_row_contiguous)
    K, N, D = 6, 10, 512
    k1, k2, k3 = mx.random.split(mx.random.key(3), 3)
    wide = mx.random.normal((K, N, D + 64), key=k1).astype(mx.bfloat16)
    raw = wide[:, :, 32: 32 + D]
    partial = mx.random.normal((D, N), key=k2).astype(mx.bfloat16).T
    w_eff = mx.random.normal((2 * D,), key=k3)[::2] * (2.0 / D**0.5)
    rf = raw.astype(mx.float32)
    inv_rms = mx.array(mx.rsqrt((rf * rf).mean(axis=-1) + task.EPS).T).T
    yield "strided_views", (raw, inv_rms, partial, w_eff, task.EPS)
    # near one-hot softmax and an all-zero partial (eps path)
    raw, inv_rms, partial, w_eff, eps = _inputs(8, (4,), 4096, mx.bfloat16, seed=9, w_scale=60.0)
    yield "peaked_zero_partial", (raw, inv_rms, mx.zeros_like(partial), w_eff, eps)
    # row-contiguous views whose data pointer is offset by one element
    for D in (4096, 4100):
        K, N = 8, 3
        flat = mx.random.normal((K * N * D + 1,), key=mx.random.key(D)).astype(mx.bfloat16)
        raw = flat[1:].reshape(K, N, D)
        pflat = mx.random.normal((N * D + 1,), key=mx.random.key(D + 1)).astype(mx.bfloat16)
        partial = pflat[1:].reshape(N, D)
        w_eff = mx.random.normal((D,), key=mx.random.key(D + 2)) * (2.0 / D**0.5)
        rf = raw.astype(mx.float32)
        inv_rms = mx.rsqrt((rf * rf).mean(axis=-1) + task.EPS)
        yield f"offset1_D{D}", (raw, inv_rms, partial, w_eff, task.EPS)


def main() -> int:
    mods = load(sys.argv[1:])
    worst = {n: 0.0 for n in mods}
    failures = []
    for name, inputs in cases():
        ref = baseline.reference_attn_res_combine(*inputs)
        dt = inputs[2].dtype
        atol, rtol = task.tolerance(dt)
        for cname, fn in mods.items():
            try:
                out = fn(*inputs)
                mx.eval(out)
            except Exception as exc:  # report and keep going
                failures.append((cname, name, f"raised {type(exc).__name__}: {exc}"[:200]))
                continue
            if out.shape != ref.shape or out.dtype != dt:
                failures.append((cname, name, f"shape/dtype {out.shape} {out.dtype}"))
                continue
            o = out.astype(mx.float32)
            ratio = float((mx.abs(o - ref) / (atol + rtol * mx.abs(ref))).max().item())
            if bool(mx.any(mx.isnan(o)).item()) or not ratio < 1.0:
                failures.append((cname, name, f"err/tol={ratio:.3f}"))
            worst[cname] = max(worst[cname], ratio)
    for cname, w in worst.items():
        print(f"{cname:20s} worst err/tol over all cases: {w:.3f}")
    for f in failures:
        print("FAIL", *f)
    print("ALL OK" if not failures else f"{len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
