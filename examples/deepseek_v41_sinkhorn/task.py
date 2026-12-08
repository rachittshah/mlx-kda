"""mlx-kda KernelTask for DeepSeek-V4.1 mHC ``sinkhorn``."""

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
    from deepseek_v41_sinkhorn import baseline as _baseline  # type: ignore[no-redef]
    from deepseek_v41_sinkhorn import kernels as _kernels  # type: ignore[no-redef]

HC_EPS = 1e-6  # DeepSeek-V4.1 ModelArgs.hc_eps


def _wl(HC: int, N: int, iters: int, holdout: bool = False, note: str = "") -> WorkloadSpec:
    phase = "decode" if N <= 64 else ("prefill" if N >= 8192 else "medium batch")
    return WorkloadSpec(
        name=f"HC{HC}_N{N}_IT{iters}",
        params={"HC": HC, "N": N, "ITERS": iters},
        description=note or f"{phase}, {N} matrices of {HC}x{HC}, {iters} sinkhorn iterations",
        is_holdout=holdout,
    )


WORKLOADS: list[WorkloadSpec] = (
    [_wl(4, n, 20, note=f"shipping DeepSeek-V4.1 config (hc_mult=4, 20 iters), N={n}") for n in (1, 32, 1024, 16384)]
    + [_wl(hc, n, it) for (hc, it) in ((4, 5), (8, 10), (16, 10)) for n in (32, 1024, 16384)]
    + [
        _wl(4, 73, 7, True, "holdout: odd N, odd iteration count"),
        _wl(8, 73, 7, True, "holdout: odd N, odd iteration count"),
        _wl(16, 73, 7, True, "holdout: odd N, odd iteration count"),
        _wl(4, 5000, 1, True, "holdout: a single column pass only"),
        _wl(6, 300, 3, True, "holdout: HC not a power of two"),
        _wl(32, 129, 4, True, "holdout: HC=32, odd N"),
    ]
)


def make_inputs(params: Mapping[str, Any], seed: int = 0) -> tuple:
    """Build ``(comb, iters, eps)`` the way ``HyperConnection`` does."""
    HC, N, iters = int(params["HC"]), int(params["N"]), int(params["ITERS"])
    logits = mx.random.normal((N, HC, HC), key=mx.random.key(seed)) * 2.0
    comb = mx.softmax(logits, axis=-1) + HC_EPS
    eps = mx.array([HC_EPS], dtype=mx.float32)
    mx.eval(comb, eps)
    return comb, iters, eps


def estimate_bytes(params: Mapping[str, Any]) -> int:
    HC, N = int(params["HC"]), int(params["N"])
    return 2 * N * HC * HC * 4


def estimate_flops(params: Mapping[str, Any]) -> int:
    HC, N, iters = int(params["HC"]), int(params["N"]), int(params["ITERS"])
    # Per half step: HC*HC adds for the sums, HC*HC divides or multiplies.
    return (2 * iters - 1) * 2 * N * HC * HC


def _baseline_dispatch(params: Mapping[str, Any]) -> DispatchConfig:
    n = int(params["N"])
    return DispatchConfig(
        kernel_name="deepseek_v41_sinkhorn",
        msl_source=_baseline.UPSTREAM_SOURCE,
        grid=(n, 1, 1),
        threadgroup=(min(n, 256), 1, 1),
    )


def _candidate_dispatch(params: Mapping[str, Any]) -> DispatchConfig | None:
    fn = getattr(_kernels, "dispatch_config", None)
    return fn(params) if fn is not None else None


def get_task() -> KernelTask:
    return KernelTask(
        name="deepseek_v41_sinkhorn",
        title="DeepSeek-V4.1 manifold hyper-connection Sinkhorn normalization",
        category="mlx-lm/hyper-connections",
        upstream_source="ml-explore/mlx-lm: mlx_lm/models/deepseek_v41/kernels.py",
        reference_fn=_baseline.reference_sinkhorn,
        baseline_fn=_baseline.baseline_sinkhorn,
        candidate_fn=_kernels.sinkhorn_positional,
        make_inputs=make_inputs,
        workloads=WORKLOADS,
        estimate_bytes=estimate_bytes,
        estimate_flops=estimate_flops,
        atol=1e-5,
        rtol=1e-4,
        baseline_dispatch=_baseline_dispatch,
        candidate_dispatch=_candidate_dispatch,
        metadata={"upstream_commit": _baseline.UPSTREAM_COMMIT, "output_dtype": "float32"},
    )
