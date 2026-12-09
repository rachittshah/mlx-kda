"""Shared task contract for mlx-kda kernel tasks and working examples."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence


@dataclass(frozen=True)
class WorkloadSpec:
    """One named shape/dtype configuration to validate and benchmark."""

    name: str
    params: Mapping[str, Any]
    description: str = ""
    is_holdout: bool = False  # True for unseen anti-reward-hacking shapes


@dataclass(frozen=True)
class DispatchConfig:
    """Optional static or per-workload Metal grid/threadgroup metadata for occupancy analysis."""

    kernel_name: str
    msl_source: str  # Body or full MSL shader
    msl_header: str = ""
    grid: tuple[int, int, int] = (1, 1, 1)
    threadgroup: tuple[int, int, int] = (32, 1, 1)
    is_body_only: bool = True  # True when msl_source is an mx.fast.metal_kernel body


@dataclass
class KernelTask:
    """Standard task contract bridging Approach A skills and Approach B profiler/verifier."""

    name: str
    title: str
    category: str  # e.g. "mlx-lm/linear-attention", "mlx-lm/residual", "mlx-lm/moe-routing"
    upstream_source: str  # e.g. "ml-explore/mlx-lm: mlx_lm/kernels/gated_delta.py"
    reference_fn: Callable[..., Any]  # Pure FP32 / un-editable mathematical ground truth
    baseline_fn: Callable[..., Any]  # Stock upstream mlx-lm implementation
    candidate_fn: Callable[..., Any]  # Optimized mlx-kda implementation
    make_inputs: Callable[[Mapping[str, Any], int], tuple[Any, ...]]
    workloads: Sequence[WorkloadSpec]
    estimate_bytes: Callable[[Mapping[str, Any]], int]
    estimate_flops: Callable[[Mapping[str, Any]], int]
    atol: float = 1e-3
    rtol: float = 1e-3
    supports_grad: bool = False
    grad_argnums: Sequence[int] | None = None
    grad_atol: float | None = None
    grad_rtol: float | None = None
    baseline_dispatch: Callable[[Mapping[str, Any]], DispatchConfig | None] | None = None
    candidate_dispatch: Callable[[Mapping[str, Any]], DispatchConfig | None] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
