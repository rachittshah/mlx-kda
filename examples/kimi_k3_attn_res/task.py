"""mlx-kda KernelTask for Kimi-K3 ``attn_res_combine``."""

from __future__ import annotations

import os
import sys
from typing import Any, Mapping

import mlx.core as mx

from mlx_kda.contract import DispatchConfig, KernelTask, WorkloadSpec

if __package__:
    from . import baseline as _baseline
    from . import kernels as _kernels
else:  # loaded by file path: import siblings through the package name
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from kimi_k3_attn_res import baseline as _baseline  # type: ignore[no-redef]
    from kimi_k3_attn_res import kernels as _kernels  # type: ignore[no-redef]

EPS = 1e-6

# Output tolerance vs the FP32 oracle, set by the output dtype's rounding.
TOLERANCE = {"bfloat16": (1e-2, 1e-2), "float16": (1e-3, 1e-3), "float32": (1e-4, 1e-4)}


def tolerance(dtype) -> tuple[float, float]:
    """``(atol, rtol)`` for an mx dtype or dtype name."""
    name = dtype if isinstance(dtype, str) else str(dtype).split(".")[-1]
    return TOLERANCE[name]

_DTYPES = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}


def _wl(K: int, N: int, D: int, dtype: str, holdout: bool = False, note: str = "") -> WorkloadSpec:
    phase = "decode" if N <= 8 else "prefill"
    return WorkloadSpec(
        name=f"K{K}_N{N}_D{D}_{dtype}",
        params={"K": K, "N": N, "D": D, "dtype": dtype},
        description=note or f"{phase}, {K} residual blocks, hidden {D}, {dtype}",
        is_holdout=holdout,
    )


WORKLOADS: list[WorkloadSpec] = [
    _wl(K, N, D, dt)
    for (K, D) in ((8, 4096), (16, 7168))
    for N in (1, 4, 128, 512)
    for dt in ("bfloat16", "float16")
] + [
    _wl(6, 1, 4100, "bfloat16", True, "holdout: K=6, D not a multiple of 8, decode"),
    _wl(6, 37, 4100, "bfloat16", True, "holdout: K=6, odd N, D not a multiple of 8"),
    _wl(6, 256, 4100, "float16", True, "holdout: K=6, D not a multiple of 8, prefill"),
    _wl(3, 9, 2050, "float32", True, "holdout: tiny K, float32 activations, D % 4 == 2"),
]


def make_inputs(params: Mapping[str, Any], seed: int = 0) -> tuple:
    """Build ``(raw, inv_rms, partial_sum, w_eff, eps)`` like ``ResidualBlocks``."""
    K, N, D = int(params["K"]), int(params["N"]), int(params["D"])
    dtype = _DTYPES[params.get("dtype", "bfloat16")]
    key = mx.random.key(seed)
    k1, k2, k3 = mx.random.split(key, 3)
    # Residual activations drift in scale from block to block.
    scales = mx.linspace(0.5, 2.0, K).reshape(K, 1, 1)
    raw = (mx.random.normal((K, N, D), key=k1) * scales).astype(dtype)
    partial = (mx.random.normal((N, D), key=k2) * 1.5).astype(dtype)
    # Logit std of about 2 keeps the softmax away from one-hot and from uniform.
    w_eff = mx.random.normal((D,), key=k3) * (2.0 / D**0.5)
    rf = raw.astype(mx.float32)
    inv_rms = mx.rsqrt((rf * rf).mean(axis=-1) + EPS)
    mx.eval(raw, partial, w_eff, inv_rms)
    return raw, inv_rms, partial, w_eff, EPS


def estimate_bytes(params: Mapping[str, Any]) -> int:
    """Compulsory DRAM traffic: read raw, partial, w_eff, inv_rms once, write out once."""
    K, N, D = int(params["K"]), int(params["N"]), int(params["D"])
    b = mx.array(0, _DTYPES[params.get("dtype", "bfloat16")]).itemsize
    return K * N * D * b + 2 * N * D * b + D * 4 + K * N * 4


def estimate_flops(params: Mapping[str, Any]) -> int:
    K, N, D = int(params["K"]), int(params["N"]), int(params["D"])
    return 2 * (K + 2) * N * D + 2 * (K + 1) * N * D


def _baseline_dispatch(params: Mapping[str, Any]) -> DispatchConfig:
    t = _baseline._ATTN_RES_THREADS
    return DispatchConfig(
        kernel_name="attnres_mix",
        msl_source=_baseline._ATTN_RES_SOURCE,
        grid=(t, int(params["N"]), 1),
        threadgroup=(t, 1, 1),
    )


def _candidate_dispatch(params: Mapping[str, Any]) -> DispatchConfig | None:
    fn = getattr(_kernels, "dispatch_config", None)
    return fn(params) if fn is not None else None


def get_task() -> KernelTask:
    return KernelTask(
        name="kimi_k3_attn_res",
        title="Kimi-K3 attention-residual combine (attn_res_combine)",
        category="mlx-lm/residual",
        upstream_source="ml-explore/mlx-lm: mlx_lm/models/kimi_k3/kernels.py",
        reference_fn=_baseline.reference_attn_res_combine,
        baseline_fn=_baseline.baseline_attn_res_combine,
        candidate_fn=_kernels.attn_res_combine,
        make_inputs=make_inputs,
        workloads=WORKLOADS,
        estimate_bytes=estimate_bytes,
        estimate_flops=estimate_flops,
        atol=1e-2,
        rtol=1e-2,
        baseline_dispatch=_baseline_dispatch,
        candidate_dispatch=_candidate_dispatch,
        metadata={"upstream_commit": _baseline.UPSTREAM_COMMIT, "output_dtype": "same as partial_sum"},
    )
