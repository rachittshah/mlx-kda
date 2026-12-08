"""Stock mlx-lm gated delta baseline and a pure FP32 oracle.

Upstream file: ``mlx_lm/models/gated_delta.py`` in ml-explore/mlx-lm 0.32.2.

The baseline calls the installed ``mlx_lm.models.gated_delta.gated_delta_kernel``
unchanged. For vector gates (``g: [B, T, Hv, Dk]``), any mask, or ``Dk != 128``
it dispatches the generic ``_make_gated_delta_kernel`` path: one 32-lane
SIMD-group per value row, ``grid=(32, Dv, B*Hv)``, ``threadgroup=(32, 4, 1)``.

The oracle is an independent FP32 loop written with plain MLX ops. It follows
the kernel convention for padded steps: where ``mask[b, t]`` is false the
output row is zero and the state is carried over unchanged. Note that the
upstream ``gated_delta_ops`` helper differs here: it still returns a non-zero
``y`` on masked steps (it only reverts the state). Padded outputs are never
read by the models, so both are valid; we pin the kernel convention.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

import mlx.core as mx
from mlx_lm.models import gated_delta as _gd

UPSTREAM_MODULE = "mlx_lm.models.gated_delta"


def baseline_gated_delta(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
    mask: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    """Exact stock mlx-lm Metal path (same dispatch rules as the models use)."""
    return _gd.gated_delta_kernel(q, k, v, g, beta, state, mask)


def reference_gated_delta(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
    mask: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    """Pure FP32 recurrence. Returns ``(y [B,T,Hv,Dv] fp32, state [B,Hv,Dv,Dk] fp32)``.

    Per step and head, with S the [Dv, Dk] state:
        S <- S * g            (g broadcast over Dv; scalar or per-Dk gate)
        kv <- S @ k
        delta <- (v - kv) * beta
        S <- S + delta[:, None] * k[None, :]
        y <- S @ q
    """
    f32 = mx.float32
    B, T, Hk, Dk = k.shape
    Hv, Dv = v.shape[2:]
    rep = Hv // Hk
    q = q.astype(f32)
    k = k.astype(f32)
    if rep > 1:
        q = mx.repeat(q, rep, axis=2)
        k = mx.repeat(k, rep, axis=2)
    v = v.astype(f32)
    g = g.astype(f32)
    beta = beta.astype(f32)
    s = state.astype(f32)
    ys = []
    for t in range(T):
        qt, kt, vt, bt = q[:, t], k[:, t], v[:, t], beta[:, t]
        gt = g[:, t]
        decay = gt[..., None, None] if gt.ndim == 2 else gt[..., None, :]
        s_new = s * decay
        kv = (s_new * kt[..., None, :]).sum(-1)
        delta = (vt - kv) * bt[..., None]
        s_new = s_new + delta[..., None] * kt[..., None, :]
        y = (s_new * qt[..., None, :]).sum(-1)
        if mask is not None:
            m = mask[:, t]
            s = mx.where(m[:, None, None, None], s_new, s)
            y = mx.where(m[:, None, None], y, 0.0)
        else:
            s = s_new
        ys.append(y)
    return mx.stack(ys, axis=1), s


def make_inputs(params: Mapping[str, Any], seed: int = 0) -> tuple:
    """Realistic Kimi-Linear / Qwen3.5 inputs.

    q, k are L2-normalized (q carries the Dk**-0.5 readout scale, as
    ``normalize_qk`` does), g comes from the model's softplus decay
    ``exp(-exp(A_log) * softplus(a + dt_bias))`` so it sits in (0, 1), beta is
    a sigmoid. Defaults match mlx-lm Kimi-Linear dtypes: q/k/v/beta in the
    activation dtype, g and the state in float32.
    """
    B = int(params["B"])
    T = int(params["T"])
    Hk = int(params["Hk"])
    Hv = int(params["Hv"])
    Dk = int(params["Dk"])
    Dv = int(params["Dv"])
    dtype = params.get("dtype", mx.bfloat16)
    if isinstance(dtype, str):
        dtype = getattr(mx, dtype)
    g_dtype = params.get("g_dtype", mx.float32)
    if isinstance(g_dtype, str):
        g_dtype = getattr(mx, g_dtype)
    state_dtype = params.get("state_dtype", mx.float32)
    if isinstance(state_dtype, str):
        state_dtype = getattr(mx, state_dtype)
    vector_gate = bool(params.get("vector_gate", True))
    masked = bool(params.get("masked", False))

    key = mx.random.key(seed)
    kq, kk, kv, ka, kb, ks, km = mx.random.split(key, 7)
    inv = Dk**-0.5
    q = mx.random.normal((B, T, Hk, Dk), key=kq)
    k = mx.random.normal((B, T, Hk, Dk), key=kk)
    q = q * mx.rsqrt((q * q).sum(-1, keepdims=True) + 1e-6) * inv
    k = k * mx.rsqrt((k * k).sum(-1, keepdims=True) + 1e-6)
    v = mx.random.normal((B, T, Hv, Dv), key=kv)
    gshape = (B, T, Hv, Dk) if vector_gate else (B, T, Hv)
    a = mx.random.normal(gshape, key=ka)
    A_log = mx.log(mx.array(4.0))
    g = mx.exp(-mx.exp(A_log) * mx.logaddexp(a - 4.0, mx.array(0.0)))
    beta = mx.sigmoid(mx.random.normal((B, T, Hv), key=kb))
    state = 0.1 * mx.random.normal((B, Hv, Dv, Dk), key=ks)
    if masked:
        # Left padding of varying length per batch row, as in batched prompts.
        lengths = mx.random.randint(max(1, T // 3), T + 1, (B,), key=km)
        pos = mx.arange(T)[None, :]
        mask = pos >= (T - lengths[:, None])
    else:
        mask = None
    out = (
        q.astype(dtype),
        k.astype(dtype),
        v.astype(dtype),
        g.astype(g_dtype),
        beta.astype(dtype),
        state.astype(state_dtype),
        mask,
    )
    mx.eval([x for x in out if x is not None])
    return out
