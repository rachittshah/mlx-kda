"""Correctness tests for the optimized Kimi-K3 attn_res_combine.

Every check compares against the pure FP32 oracle in ``baseline.py`` (CPU
stream, float32 output), never against another Metal kernel.
"""

from __future__ import annotations

import hashlib
import os

import mlx.core as mx
import pytest

from . import baseline, kernels, task

HERE = os.path.dirname(os.path.abspath(__file__))
UPSTREAM_SHA256 = "8dfe0778d49291c107b09bd5e9030e3cbad0ae88fdaf3584e184d5772df34070"

requires_gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="needs a Metal GPU")


def _check(out: mx.array, ref: mx.array, dtype) -> None:
    atol, rtol = task.tolerance(dtype)
    assert out.shape == ref.shape
    assert out.dtype == dtype
    o = out.astype(mx.float32)
    assert not bool(mx.any(mx.isnan(o)).item())
    ok = mx.allclose(o, ref, atol=atol, rtol=rtol).item()
    if not ok:
        err = mx.abs(o - ref).max().item()
        pytest.fail(f"max abs err {err:.3e} exceeds atol={atol} rtol={rtol}")


def _inputs(K, batch, D, dtype, seed=0, w_scale=2.0):
    k1, k2, k3 = mx.random.split(mx.random.key(seed), 3)
    raw = (mx.random.normal((K, *batch, D), key=k1) * 1.3).astype(dtype)
    partial = mx.random.normal((*batch, D), key=k2).astype(dtype)
    w_eff = mx.random.normal((D,), key=k3) * (w_scale / D**0.5)
    rf = raw.astype(mx.float32)
    inv_rms = mx.rsqrt((rf * rf).mean(axis=-1) + task.EPS)
    return raw, inv_rms, partial, w_eff, task.EPS


def test_upstream_copy_is_verbatim():
    with open(os.path.join(HERE, "upstream_kernels.py"), "rb") as fh:
        assert hashlib.sha256(fh.read()).hexdigest() == UPSTREAM_SHA256


def test_task_contract():
    t = task.get_task()
    assert t.name == "kimi_k3_attn_res"
    assert any(w.is_holdout for w in t.workloads)
    assert t.candidate_fn is kernels.attn_res_combine
    p = t.workloads[0].params
    assert t.estimate_bytes(p) > 0 and t.estimate_flops(p) > 0
    assert t.baseline_dispatch(p).grid == (512, p["N"], 1)


@requires_gpu
@pytest.mark.parametrize("wl", task.WORKLOADS, ids=lambda w: w.name)
def test_workloads_match_fp32_oracle(wl):
    inputs = task.make_inputs(wl.params, seed=1)
    ref = baseline.reference_attn_res_combine(*inputs)
    out = kernels.attn_res_combine(*inputs)
    _check(out, ref, inputs[2].dtype)


@requires_gpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize(
    "K,batch,D",
    [
        (1, (1,), 4096),
        (2, (3,), 8),
        (5, (7,), 1000),
        (8, (2, 3), 4096),  # [B, L, D] batch layout used by the model
        (16, (1, 1), 7168),
        (6, (37,), 4100),
        (4, (5,), 13),  # D below one vector width with a ragged tail
        (12, (9,), 2051),
        (20, (2,), 7168),  # K past the register-cache budget
        (8, (1,), 16384),  # very wide D at decode
    ],
)
def test_shapes_and_dtypes(K, batch, D, dtype):
    inputs = _inputs(K, batch, D, dtype, seed=K * 7 + D)
    ref = baseline.reference_attn_res_combine(*inputs)
    _check(kernels.attn_res_combine(*inputs), ref, dtype)


@requires_gpu
def test_strided_views():
    K, N, D = 6, 10, 512
    k1, k2, k3 = mx.random.split(mx.random.key(3), 3)
    # raw: a sliced window of a wider buffer (rows not contiguous)
    wide = mx.random.normal((K, N, D + 64), key=k1).astype(mx.bfloat16)
    raw = wide[:, :, 32 : 32 + D]
    # partial: a transposed view
    partial = mx.random.normal((D, N), key=k2).astype(mx.bfloat16).T
    w_eff = mx.random.normal((2 * D,), key=k3)[::2] * (2.0 / D**0.5)
    rf = raw.astype(mx.float32)
    inv_rms = mx.rsqrt((rf * rf).mean(axis=-1) + task.EPS)
    # inv_rms as a broadcast-free but transposed-then-transposed view
    inv_rms = mx.array(inv_rms.T).T
    inputs = (raw, inv_rms, partial, w_eff, task.EPS)
    ref = baseline.reference_attn_res_combine(*inputs)
    _check(kernels.attn_res_combine(*inputs), ref, mx.bfloat16)


@requires_gpu
def test_peaked_softmax_and_zero_partial():
    # Large logits push the softmax to nearly one-hot; zero partial hits the eps path.
    raw, inv_rms, partial, w_eff, eps = _inputs(8, (4,), 4096, mx.bfloat16, seed=9, w_scale=60.0)
    partial = mx.zeros_like(partial)
    ref = baseline.reference_attn_res_combine(raw, inv_rms, partial, w_eff, eps)
    _check(kernels.attn_res_combine(raw, inv_rms, partial, w_eff, eps), ref, mx.bfloat16)


@requires_gpu
def test_agrees_with_upstream_kernel():
    inputs = task.make_inputs({"K": 8, "N": 64, "D": 4096, "dtype": "float16"}, seed=5)
    a = kernels.attn_res_combine(*inputs).astype(mx.float32)
    b = baseline.baseline_attn_res_combine(*inputs).astype(mx.float32)
    assert mx.allclose(a, b, atol=2e-3, rtol=2e-3).item()


def test_cpu_fallback_matches_oracle():
    inputs = _inputs(4, (3,), 256, mx.float32, seed=11)
    ref = baseline.reference_attn_res_combine(*inputs)
    with mx.stream(mx.cpu):
        prev = mx.default_device()
        mx.set_default_device(mx.cpu)
        try:
            out = kernels.attn_res_combine(*inputs)
            mx.eval(out)
        finally:
            mx.set_default_device(prev)
    _check(out, ref, mx.float32)


def test_use_kernel_false_matches_oracle():
    inputs = _inputs(3, (2,), 128, mx.float16, seed=12)
    ref = baseline.reference_attn_res_combine(*inputs)
    _check(kernels.attn_res_combine(*inputs, use_kernel=False), ref, mx.float16)


@requires_gpu
def test_offset_not_16_byte_aligned():
    for D in (4096, 4100):
        K, N = 8, 3
        flat = mx.random.normal((K * N * D + 1,), key=mx.random.key(D)).astype(mx.bfloat16)
        raw = flat[1:].reshape(K, N, D)
        pflat = mx.random.normal((N * D + 1,), key=mx.random.key(D + 1)).astype(mx.bfloat16)
        partial = pflat[1:].reshape(N, D)
        w_eff = mx.random.normal((D,), key=mx.random.key(D + 2)) * (2.0 / D**0.5)
        rf = raw.astype(mx.float32)
        inv_rms = mx.rsqrt((rf * rf).mean(axis=-1) + task.EPS)
        ref = baseline.reference_attn_res_combine(raw, inv_rms, partial, w_eff, task.EPS)
        _check(kernels.attn_res_combine(raw, inv_rms, partial, w_eff, task.EPS), ref, mx.bfloat16)


def test_candidate_dispatch_contract():
    t = task.get_task()
    assert t.candidate_dispatch is not None
    for wl in t.workloads:
        dc = t.candidate_dispatch(wl.params)
        assert dc is not None and dc.grid[0] >= 1 and dc.threadgroup[0] >= 1
        assert "attnres_body" in dc.msl_source and "#define CACHE" in dc.msl_header


@requires_gpu
@pytest.mark.parametrize(
    "r_dt,p_dt,w_dt",
    [
        (mx.bfloat16, mx.bfloat16, mx.bfloat16),
        (mx.float16, mx.float16, mx.float16),
        (mx.float32, mx.bfloat16, mx.float32),
        (mx.float16, mx.bfloat16, mx.float32),
    ],
)
def test_mixed_input_dtypes_match_oracle(r_dt, p_dt, w_dt):
    K, N, D = 6, 4, 512
    k1, k2, k3 = mx.random.split(mx.random.key(2026), 3)
    raw = mx.random.normal((K, N, D), key=k1).astype(r_dt)
    partial = mx.random.normal((N, D), key=k2).astype(p_dt)
    w_eff = (mx.random.normal((D,), key=k3) * (2.0 / D**0.5)).astype(w_dt)
    rf = raw.astype(mx.float32)
    inv_rms = mx.rsqrt((rf * rf).mean(axis=-1) + task.EPS)
    ref = baseline.reference_attn_res_combine(raw, inv_rms, partial, w_eff, task.EPS)
    out = kernels.attn_res_combine(raw, inv_rms, partial, w_eff, task.EPS)
    _check(out, ref, p_dt)


@requires_gpu
@pytest.mark.parametrize("seed", [777, 2026])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_large_logits_unseen_seeds_no_overflow(seed, dtype):
    K, N, D = 8, 4, 4100
    k1, k2, k3 = mx.random.split(mx.random.key(seed), 3)
    raw = mx.random.normal((K, N, D), key=k1).astype(dtype)
    partial = mx.random.normal((N, D), key=k2).astype(dtype)
    w_eff = mx.random.normal((D,), key=k3) * (50.0 / D**0.5)
    rf = raw.astype(mx.float32)
    inv_rms = mx.rsqrt((rf * rf).mean(axis=-1) + task.EPS)
    ref = baseline.reference_attn_res_combine(raw, inv_rms, partial, w_eff, task.EPS)
    out = kernels.attn_res_combine(raw, inv_rms, partial, w_eff, task.EPS)
    _check(out, ref, dtype)


def test_upstream_patch_applies_cleanly(tmp_path):
    import shutil
    import subprocess

    target = tmp_path / "mlx_lm" / "models" / "kimi_k3" / "kernels.py"
    target.parent.mkdir(parents=True)
    shutil.copy(os.path.join(HERE, "upstream_kernels.py"), target)
    patch_file = os.path.join(HERE, "upstream_mlx_lm.patch")
    res = subprocess.run(
        ["patch", "-p1", "--fuzz=0", "-i", patch_file],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"patch failed: {res.stdout}\n{res.stderr}"
