"""GPU correctness tests for the fused Qwen3.5 GatedDeltaNet Metal kernels.

Each fused kernel is checked against two baselines:
- stock: the exact mlx / mlx-lm op sequence (should agree to ~1 ulp or better),
- reference: pure float32 math (agreement limited by the T rounding chain).

Run with ``pytest -s`` to see the bf16 bit-exact fractions versus stock.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))
if str(_HERE.parents[1] / "src") not in sys.path:
    sys.path.insert(0, str(_HERE.parents[1] / "src"))

from qwen35_fast_1_9b.kernels import (  # noqa: E402
    fused_conv1d_silu_qknorm_step,
    fused_rmsnorm_silu_gate,
    reference_conv1d_silu_qknorm_fp32,
    reference_rmsnorm_silu_gate_fp32,
    stock_conv1d_silu_qknorm,
    stock_rmsnorm_silu_gate,
)

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs a Metal GPU")

D = 128
K = 4
DTYPES = {"bf16": mx.bfloat16, "fp16": mx.float16, "fp32": mx.float32}
# Fused vs stock (tight) and fused vs float32 reference.
STOCK_TOL = {"bf16": 1e-2, "fp16": 1e-3, "fp32": 1e-5}
REF_TOL = {"bf16": 1e-2, "fp16": 1e-3, "fp32": 1e-4}
OUT_NAMES = ("q", "k", "v", "g", "beta", "new_conv_state")

# (exact, total) per output name, accumulated over every bf16 case.
_BF16_EXACT: dict[str, list[int]] = defaultdict(lambda: [0, 0])


@pytest.fixture(scope="module", autouse=True)
def _report_bf16_exactness():
    yield
    if _BF16_EXACT:
        print("\nbf16 fused vs stock bit-exact fraction (all bf16 cases):")
        for name, (exact, total) in _BF16_EXACT.items():
            print(f"  {name:>15s}: {exact / total:.6f}  ({exact}/{total})")


def _layout(hk: int, hv: int):
    """Column layout of the fused projection: [qkv | z | b | a]."""
    C = 2 * hk * D + hv * D
    qkv_offset, z_offset = 0, C
    b_offset = z_offset + hv * D
    a_offset = b_offset + hv
    return C, dict(qkv_offset=qkv_offset, z_offset=z_offset, b_offset=b_offset, a_offset=a_offset), a_offset + hv


def _make_inputs(dtype, hk, hv, S, B, with_state, with_mask, seed, dt_bias_dtype=mx.float32):
    C, offs, P = _layout(hk, hv)
    mx.random.seed(seed)
    k1, k2, k3, k4, k5, k6 = mx.random.split(mx.random.key(seed), 6)
    proj = (mx.random.normal((B, S, P), key=k1) * 0.5).astype(dtype)
    conv_state = (mx.random.normal((B, K - 1, C), key=k2) * 0.5).astype(dtype) if with_state else None
    conv_weight = (mx.random.normal((C, K, 1), key=k3) * 0.3).astype(dtype)
    A_log = mx.log(mx.random.uniform(1.0, 16.0, (hv,), key=k4))
    dt_bias = mx.random.uniform(shape=(hv,), key=k5).astype(dt_bias_dtype)
    mask = None
    if with_mask:
        mask = mx.random.uniform(shape=(B, S), key=k6) > 0.3
    mx.eval(proj, conv_state, conv_weight, A_log, dt_bias, mask)
    return proj, conv_state, conv_weight, A_log, dt_bias, mask, offs


def _np(x):
    return np.array(x.astype(mx.float32))


def _assert_close(name, got, want, tol, *, scale_atol):
    got, want = _np(got), _np(want)
    assert got.shape == want.shape, (name, got.shape, want.shape)
    assert np.isfinite(got).all(), f"{name}: non-finite output"
    # Relative-to-magnitude atol may only tighten the cap, never loosen it.
    atol = tol * min(1.0, float(np.abs(want).max())) if scale_atol else tol
    np.testing.assert_allclose(got, want, rtol=tol, atol=atol, err_msg=name)


def _run_conv(proj, conv_state, conv_weight, A_log, dt_bias, mask, offs, hk, hv):
    kw = dict(
        num_k_heads=hk, num_v_heads=hv, head_k_dim=D, head_v_dim=D,
        qkv_offset=offs["qkv_offset"], b_offset=offs["b_offset"], a_offset=offs["a_offset"], mask=mask,
    )
    args = (proj, conv_state, conv_weight, A_log, dt_bias)
    fused = fused_conv1d_silu_qknorm_step(*args, **kw)
    stock = stock_conv1d_silu_qknorm(*args, **kw)
    ref = reference_conv1d_silu_qknorm_fp32(*args, **kw)
    mx.eval(fused, stock, ref)
    return fused, stock, ref


def _check_conv(dname, fused, stock, ref):
    for name, f, s, r in zip(OUT_NAMES, fused, stock, ref):
        assert f.dtype == s.dtype, (name, f.dtype, s.dtype)
        if name == "new_conv_state":
            assert mx.array_equal(f, s).item(), "new_conv_state must be a bit-exact copy"
        _assert_close(f"{name} vs stock", f, s, STOCK_TOL[dname], scale_atol=False)
        _assert_close(f"{name} vs fp32 ref", f, r, REF_TOL[dname], scale_atol=True)
        if dname == "bf16":
            stats = _BF16_EXACT[f"conv/{name}"]
            stats[0] += int(mx.sum(f == s).item())
            stats[1] += f.size


CONV_CASES = [
    (S, B, st, mk)
    for S in (1, 2, 3, 5, 64, 300)
    for B in (1, 2)
    for st in (False, True)
    for mk in ((False, True) if S > 1 else (False,))
]


@pytest.mark.parametrize("dname", list(DTYPES))
@pytest.mark.parametrize("hk,hv", [(16, 16), (16, 32)])
@pytest.mark.parametrize("S,B,with_state,with_mask", CONV_CASES)
def test_conv_silu_qknorm(dname, hk, hv, S, B, with_state, with_mask):
    inputs = _make_inputs(DTYPES[dname], hk, hv, S, B, with_state, with_mask, seed=S * 31 + B * 7 + hv)
    fused, stock, ref = _run_conv(*inputs, hk, hv)
    _check_conv(dname, fused, stock, ref)


@pytest.mark.parametrize("dname", ["bf16", "fp16"])
@pytest.mark.parametrize("S", [1, 5])
def test_conv_dt_bias_in_model_dtype(dname, S):
    """Model checkpoints store dt_bias in T, so a + dt_bias is added in T."""
    dtype = DTYPES[dname]
    inputs = _make_inputs(dtype, 16, 32, S, 2, True, False, seed=99 + S, dt_bias_dtype=dtype)
    fused, stock, ref = _run_conv(*inputs, 16, 32)
    _check_conv(dname, fused, stock, ref)


def test_conv_rejects_bad_head_dim():
    proj = mx.zeros((1, 1, 2 * 48 + 2 * 48 + 4), dtype=mx.bfloat16)
    w = mx.zeros((3 * 48, K, 1), dtype=mx.bfloat16)
    with pytest.raises(ValueError):
        fused_conv1d_silu_qknorm_step(
            proj, None, w, mx.zeros((1,)), mx.zeros((1,)),
            num_k_heads=1, num_v_heads=1, head_k_dim=48, head_v_dim=48,
            qkv_offset=0, b_offset=2 * 48 + 48, a_offset=2 * 48 + 49,
        )


@pytest.mark.parametrize("dname", list(DTYPES))
@pytest.mark.parametrize("hv", [16, 32])
@pytest.mark.parametrize("S,B", [(1, 1), (1, 2), (3, 1), (64, 2), (300, 1)])
def test_rmsnorm_silu_gate(dname, hv, S, B):
    dtype = DTYPES[dname]
    _, offs, P = _layout(16, hv)
    k1, k2, k3 = mx.random.split(mx.random.key(S * 13 + B + hv), 3)
    y = (mx.random.normal((B, S, hv, D), key=k1) * 0.5).astype(dtype)
    proj = (mx.random.normal((B, S, P), key=k2) * 0.5).astype(dtype)
    weight = (1.0 + 0.1 * mx.random.normal((D,), key=k3)).astype(dtype)
    kw = dict(z_offset=offs["z_offset"], eps=1e-6)
    fused = fused_rmsnorm_silu_gate(y, proj, weight, **kw)
    stock = stock_rmsnorm_silu_gate(y, proj, weight, **kw)
    ref = reference_rmsnorm_silu_gate_fp32(y, proj, weight, **kw)
    mx.eval(fused, stock, ref)
    assert fused.dtype == dtype
    _assert_close("gate vs stock", fused, stock, STOCK_TOL[dname], scale_atol=False)
    _assert_close("gate vs fp32 ref", fused, ref, REF_TOL[dname], scale_atol=True)
    if dname == "bf16":
        stats = _BF16_EXACT["gate/out"]
        stats[0] += int(mx.sum(fused == stock).item())
        stats[1] += fused.size
