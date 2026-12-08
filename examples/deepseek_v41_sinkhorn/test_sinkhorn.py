"""Correctness tests for the optimized DeepSeek-V4.1 mHC sinkhorn.

Every check compares against the pure FP32 oracle in ``baseline.py`` (CPU
stream, IEEE division, upstream half-step order), never against another
Metal kernel.
"""

from __future__ import annotations

import hashlib
import os

import mlx.core as mx
import pytest

from . import baseline, kernels, task

HERE = os.path.dirname(os.path.abspath(__file__))
UPSTREAM_SHA256 = "c749967c3280cbfefa36b1ca4f5d14a24997506473159ba89d4bd4c15a17e5ff"
ATOL, RTOL = 1e-5, 1e-4

requires_gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="needs a Metal GPU")


def _check(out: mx.array, ref: mx.array, atol: float = ATOL, rtol: float = RTOL) -> None:
    assert out.shape == ref.shape
    assert out.dtype == mx.float32
    assert not bool(mx.any(mx.isnan(out)).item())
    if not mx.allclose(out, ref, atol=atol, rtol=rtol).item():
        err = mx.abs(out - ref).max().item()
        pytest.fail(f"max abs err {err:.3e} exceeds atol={atol} rtol={rtol}")


def _comb(shape, seed=0, scale=2.0, dtype=mx.float32):
    logits = mx.random.normal(shape, key=mx.random.key(seed)) * scale
    return (mx.softmax(logits, axis=-1) + task.HC_EPS).astype(dtype)


EPS = mx.array([task.HC_EPS], dtype=mx.float32)


def test_upstream_copy_is_verbatim():
    with open(os.path.join(HERE, "upstream_kernels.py"), "rb") as fh:
        assert hashlib.sha256(fh.read()).hexdigest() == UPSTREAM_SHA256


def test_task_contract():
    t = task.get_task()
    assert t.name == "deepseek_v41_sinkhorn"
    assert any(w.is_holdout for w in t.workloads)
    p = t.workloads[0].params
    assert t.estimate_bytes(p) > 0 and t.estimate_flops(p) > 0
    assert "comb" in t.baseline_dispatch(p).msl_source


@requires_gpu
@pytest.mark.parametrize("wl", task.WORKLOADS, ids=lambda w: w.name)
def test_workloads_match_fp32_oracle(wl):
    comb, iters, eps = task.make_inputs(wl.params, seed=1)
    ref = baseline.reference_sinkhorn(comb, iters, eps)
    _check(kernels.sinkhorn(comb, iters=iters, eps=eps), ref)


@requires_gpu
@pytest.mark.parametrize("hc", [2, 3, 4, 5, 6, 8, 12, 16, 32])
@pytest.mark.parametrize("n", [1, 7, 33, 257])
@pytest.mark.parametrize("iters", [1, 2, 7, 20])
def test_sizes_and_iterations(hc, n, iters):
    comb = _comb((n, hc, hc), seed=hc * 100 + n + iters)
    ref = baseline.reference_sinkhorn(comb, iters, EPS)
    _check(kernels.sinkhorn(comb, iters=iters, eps=EPS), ref)


@requires_gpu
def test_model_batch_layout():
    # HyperConnection passes [B, L, HC, HC].
    comb = _comb((2, 9, 4, 4), seed=4)
    ref = baseline.reference_sinkhorn(comb, 20, EPS)
    out = kernels.sinkhorn(comb, iters=20, eps=EPS)
    _check(out, ref)
    assert out.shape == (2, 9, 4, 4)


@requires_gpu
@pytest.mark.parametrize("hc", [4, 8, 16])
def test_strided_views(hc):
    base = _comb((50, hc, hc), seed=hc)
    for view in (base.transpose(0, 2, 1), base[::2], mx.broadcast_to(base[:1], (5, hc, hc))):
        ref = baseline.reference_sinkhorn(view, 5, EPS)
        _check(kernels.sinkhorn(view, iters=5, eps=EPS), ref)


@requires_gpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_low_precision_inputs(dtype):
    comb = _comb((64, 4, 4), seed=21, dtype=dtype)
    ref = baseline.reference_sinkhorn(comb, 20, EPS)
    _check(kernels.sinkhorn(comb, iters=20, eps=EPS), ref)


@requires_gpu
def test_reciprocal_multiply_is_close_to_ieee_division():
    # The shipped kernel trades HC divisions for one reciprocal and HC multiplies.
    # Hold it to a much tighter bound than the task tolerance on the real config.
    comb = _comb((4096, 4, 4), seed=31, scale=4.0)
    ref = baseline.reference_sinkhorn(comb, 20, EPS)
    out = kernels.sinkhorn(comb, iters=20, eps=EPS)
    assert mx.abs(out - ref).max().item() < 2e-6


@requires_gpu
def test_converges_to_doubly_stochastic():
    comb = _comb((128, 4, 4), seed=41)
    ref50 = baseline.reference_sinkhorn(comb, 50, EPS)
    out50 = kernels.sinkhorn(comb, iters=50, eps=EPS)
    # Sinkhorn ends on a column pass, so columns hit 1.0 first; row sums match the oracle closely.
    assert mx.allclose(out50.sum(axis=-2), mx.ones((128, 4)), atol=1e-4).item()
    assert mx.allclose(out50.sum(axis=-1), ref50.sum(axis=-1), atol=1e-5).item()
    out100 = kernels.sinkhorn(comb, iters=100, eps=EPS)
    assert mx.allclose(out100.sum(axis=-2), mx.ones((128, 4)), atol=1e-4).item()
    assert mx.allclose(out100.sum(axis=-1), mx.ones((128, 4)), atol=1e-4).item()


@requires_gpu
def test_offset_not_16_byte_aligned():
    comb = _comb((19, 8, 8), seed=81)
    flat = mx.concatenate([mx.zeros((1,), dtype=mx.float32), comb.reshape(-1)])
    mx.eval(flat)
    view = flat[1:].reshape(19, 8, 8)
    ref = baseline.reference_sinkhorn(view, 10, EPS)
    _check(kernels.sinkhorn(view, iters=10, eps=EPS), ref)


def test_candidate_dispatch_contract():
    t = task.get_task()
    assert t.candidate_dispatch is not None
    for wl in t.workloads:
        dc = t.candidate_dispatch(wl.params)
        assert dc is not None and dc.grid[0] >= 1 and dc.threadgroup[0] >= 1
        assert "eps" in dc.msl_source


@requires_gpu
def test_agrees_with_upstream_kernel():
    comb = _comb((1000, 8, 8), seed=51)
    a = kernels.sinkhorn(comb, iters=10, eps=EPS)
    b = baseline.baseline_sinkhorn(comb, 10, EPS)
    assert mx.allclose(a, b, atol=1e-6, rtol=1e-5).item()


def test_empty_and_zero_iters():
    empty = mx.zeros((0, 4, 4), dtype=mx.float32)
    assert kernels.sinkhorn(empty, iters=5, eps=EPS).shape == (0, 4, 4)
    comb = _comb((3, 4, 4), seed=61)
    # iters < 1 follows upstream: one column pass from the fallback loop
    ref = baseline.reference_sinkhorn(comb, 0, EPS)
    _check(kernels.sinkhorn(comb, iters=0, eps=EPS), ref)


def test_cpu_fallback_matches_oracle():
    comb = _comb((10, 4, 4), seed=71)
    ref = baseline.reference_sinkhorn(comb, 20, EPS)
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        out = kernels.sinkhorn(comb, iters=20, eps=EPS)
        mx.eval(out)
    finally:
        mx.set_default_device(prev)
    _check(out, ref, atol=1e-6, rtol=1e-6)


@requires_gpu
@pytest.mark.parametrize("hc", [4, 8, 16, 32])
def test_near_zero_and_all_zero_rows_stability(hc):
    # All-zero matrices with eps=1e-6 must stay finite and match the IEEE oracle.
    zeros = mx.zeros((16, hc, hc), dtype=mx.float32)
    _check(kernels.sinkhorn(zeros, iters=10, eps=EPS), baseline.reference_sinkhorn(zeros, 10, EPS))

    # Matrices with one near-zero row (1e-12) and one zero column test reciprocal stability.
    base = _comb((16, hc, hc), seed=777 + hc, scale=3.0)
    mask_row = (mx.arange(hc) == 0).reshape(1, hc, 1)
    mask_col = (mx.arange(hc) == hc - 1).reshape(1, 1, hc)
    near_zero = mx.where(mask_row, mx.array(1e-12, dtype=mx.float32), base)
    near_zero = mx.where(mask_col, mx.array(0.0, dtype=mx.float32), near_zero)
    ref = baseline.reference_sinkhorn(near_zero, 10, EPS)
    out = kernels.sinkhorn(near_zero, iters=10, eps=EPS)
    _check(out, ref, atol=1e-6, rtol=1e-5)


@requires_gpu
@pytest.mark.parametrize("hc,n,iters", [(4, 73, 5), (8, 73, 7), (16, 73, 10), (32, 73, 10)])
def test_unseen_seeds_and_stochastic_invariants(hc, n, iters):
    for seed in (777, 2026):
        comb = _comb((n, hc, hc), seed=seed + hc * 31 + iters, scale=2.5)
        ref = baseline.reference_sinkhorn(comb, iters, EPS)
        out = kernels.sinkhorn(comb, iters=iters, eps=EPS)
        _check(out, ref, atol=1e-6, rtol=1e-5)
        assert mx.all(out >= 0.0).item()
        assert mx.allclose(out.sum(axis=-2), mx.ones((n, hc)), atol=2e-5).item()


def test_upstream_patch_applies_cleanly(tmp_path):
    import shutil
    import subprocess

    target = tmp_path / "mlx_lm" / "models" / "deepseek_v41" / "kernels.py"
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
