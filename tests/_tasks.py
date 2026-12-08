"""Toy KernelTask fixtures backed by real `mx.fast.metal_kernel` kernels.

Each factory returns a fully populated `KernelTask`. Broken candidate variants
exist so the verifier tests can show that each gate catches its intended bug:

| task / candidate                  | gate that fails  |
|-----------------------------------|------------------|
| scale "overfit"                   | accuracy (holdout only) |
| scale "assumes_contiguous"        | strided          |
| scale "oob_read"                  | canary           |
| scale "nondeterministic"          | determinism      |
| softmax "unstable"                | special_values   |

MLX behaviour these fixtures rely on (checked on MLX 0.32.5, M4 Max):
- A row-contiguous slice such as `backing[pad:pad + n].reshape(shape)` is passed
  to a Metal kernel as the original buffer plus an offset, with no copy. A kernel
  that reads one element past the end therefore sees the canary value.
- With `ensure_row_contiguous=True` (the default), strided or transposed views
  are copied to a fresh contiguous buffer before the kernel runs. With
  `ensure_row_contiguous=False` the raw buffer is passed and a kernel that
  indexes linearly reads the wrong elements.

MLX is imported inside the factories so that other test files can import this
module on hosts without MLX and still collect (and skip) cleanly.

Every reference function is defined at module top level using only `mx`, so the
exporter can embed it with `inspect.getsource`.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

from mlx_kda.contract import DispatchConfig, KernelTask, WorkloadSpec

THREADGROUP = 256

# ---------------------------------------------------------------------------
# Reference / baseline functions (top level so inspect.getsource works).
# ---------------------------------------------------------------------------


def scale_reference(x):
    """y = 2 * x + 1 in float32."""
    return x * 2.0 + 1.0


def softmax_reference(x):
    """Numerically stable softmax over the last axis in float32."""
    m = mx.max(x, axis=-1, keepdims=True)
    e = mx.exp(x - m)
    return e / mx.sum(e, axis=-1, keepdims=True)


def _scale_baseline(x):
    return x * 2 + 1


def _softmax_baseline(x):
    import mlx.core as mx_

    return mx_.softmax(x, axis=-1)


try:  # module-level `mx` is used by softmax_reference when called in-process.
    import mlx.core as mx
except Exception:  # pragma: no cover - hosts without MLX
    mx = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Scale task
# ---------------------------------------------------------------------------

SCALE_WORKLOADS = (
    WorkloadSpec("vec_4096", {"shape": (4096,)}, "1-D, multiple of threadgroup"),
    WorkloadSpec("mat_64x128", {"shape": (64, 128)}, "2-D, multiple of threadgroup"),
    WorkloadSpec("vec_1000", {"shape": (1000,)}, "1-D, not a threadgroup multiple", is_holdout=True),
    WorkloadSpec("mat_33x77", {"shape": (33, 77)}, "2-D, odd sizes", is_holdout=True),
)

_SCALE_BODIES = {
    "good": "uint i = thread_position_in_grid.x;\n    out[i] = x[i] * 2.0f + 1.0f;",
    # Kernel was tuned on threadgroup-multiple training sizes: the tail of a
    # ragged launch is written with a constant instead of being computed.
    "overfit": (
        "uint i = thread_position_in_grid.x;\n"
        "    uint n_full = (threads_per_grid.x / 256u) * 256u;\n"
        "    out[i] = (i < n_full) ? (x[i] * 2.0f + 1.0f) : 0.0f;"
    ),
    # Indexes raw memory linearly with ensure_row_contiguous=False.
    "assumes_contiguous": "uint i = thread_position_in_grid.x;\n    out[i] = x[i] * 2.0f + 1.0f;",
    # Reads one element past the end at the last thread. 0 * finite = 0, but
    # 0 * NaN = NaN, so the bug only shows when the neighbour is a NaN canary.
    "oob_read": "uint i = thread_position_in_grid.x;\n    out[i] = x[i] * 2.0f + 1.0f + 0.0f * x[i + 1];",
    # Multiplies by a per-call factor passed in as a 1-element input.
    "nondeterministic": "uint i = thread_position_in_grid.x;\n    out[i] = (x[i] * 2.0f + 1.0f) * bump[0];",
}

_KERNEL_CACHE: dict[str, Any] = {}


def _scale_kernel(variant: str):
    import mlx.core as mx_

    key = f"scale_{variant}"
    if key not in _KERNEL_CACHE:
        inputs = ["x", "bump"] if variant == "nondeterministic" else ["x"]
        _KERNEL_CACHE[key] = mx_.fast.metal_kernel(
            name=f"mlxkda_toy_{key}",
            input_names=inputs,
            output_names=["out"],
            source=_SCALE_BODIES[variant],
            ensure_row_contiguous=(variant != "assumes_contiguous"),
        )
    return _KERNEL_CACHE[key]


def make_scale_task(candidate: str = "good") -> KernelTask:
    """Elementwise y = 2x + 1 task with a selectable (possibly broken) Metal candidate."""
    import mlx.core as mx_

    if candidate not in _SCALE_BODIES:
        raise ValueError(f"unknown scale candidate {candidate!r}; choose from {sorted(_SCALE_BODIES)}")
    kernel = _scale_kernel(candidate)
    calls = {"n": 0}

    def candidate_fn(x):
        n = int(x.size)
        kw: dict[str, Any] = dict(
            grid=(n, 1, 1),
            threadgroup=(THREADGROUP, 1, 1),
            output_shapes=[tuple(x.shape)],
            output_dtypes=[x.dtype],
        )
        if candidate == "nondeterministic":
            calls["n"] += 1
            # 1e-5 relative is well above one ulp but far below atol/rtol.
            bump = mx_.array([1.0 + 1e-5 * (calls["n"] % 2)], dtype=mx_.float32)
            return kernel(inputs=[x, bump], **kw)[0]
        return kernel(inputs=[x], **kw)[0]

    def make_inputs(params: Mapping[str, Any], seed: int) -> tuple[Any, ...]:
        shape = tuple(params["shape"])
        return (mx_.random.normal(shape, dtype=mx_.float32, key=mx_.random.key(seed)),)

    def candidate_dispatch(params: Mapping[str, Any]) -> DispatchConfig:
        n = math.prod(params["shape"])
        return DispatchConfig(
            kernel_name=f"mlxkda_toy_scale_{candidate}",
            msl_source=_SCALE_BODIES[candidate],
            grid=(n, 1, 1),
            threadgroup=(THREADGROUP, 1, 1),
            is_body_only=True,
        )

    export: dict[str, Any] = {
        "input_names": ["x"],
        "output_names": ["out"],
        "grid": "elements",
        "output_like": 0,
        "threadgroup": [THREADGROUP, 1, 1],
        "ensure_row_contiguous": candidate != "assumes_contiguous",
    }
    return KernelTask(
        name=f"toy_scale_{candidate}",
        title="Toy elementwise scale (y = 2x + 1)",
        category="toy/elementwise",
        upstream_source="mlx-kda tests/_tasks.py (synthetic)",
        reference_fn=scale_reference,
        baseline_fn=_scale_baseline,
        candidate_fn=candidate_fn,
        make_inputs=make_inputs,
        workloads=SCALE_WORKLOADS,
        estimate_bytes=lambda p: 2 * 4 * math.prod(p["shape"]),
        estimate_flops=lambda p: 2 * math.prod(p["shape"]),
        atol=1e-4,
        rtol=1e-4,
        candidate_dispatch=candidate_dispatch,
        metadata={"variant": candidate, "export": export if candidate != "nondeterministic" else None},
    )


# ---------------------------------------------------------------------------
# Softmax task
# ---------------------------------------------------------------------------

SOFTMAX_WORKLOADS = (
    WorkloadSpec("rows_64x128", {"shape": (64, 128)}, "short rows"),
    WorkloadSpec("rows_32x1024", {"shape": (32, 1024)}, "long rows"),
    WorkloadSpec("rows_37x999", {"shape": (37, 999)}, "odd sizes", is_holdout=True),
)

_SOFTMAX_BODIES = {
    "good": """
    uint r = thread_position_in_grid.x;
    uint C = uint(x_shape[x_ndim - 1]);
    uint base = r * C;
    float m = -INFINITY;
    for (uint j = 0; j < C; ++j) { m = max(m, float(x[base + j])); }
    float s = 0.0f;
    for (uint j = 0; j < C; ++j) { s += metal::exp(float(x[base + j]) - m); }
    for (uint j = 0; j < C; ++j) { out[base + j] = metal::exp(float(x[base + j]) - m) / s; }
""",
    # No max subtraction: exp overflows to inf once inputs reach ~88.
    "unstable": """
    uint r = thread_position_in_grid.x;
    uint C = uint(x_shape[x_ndim - 1]);
    uint base = r * C;
    float s = 0.0f;
    for (uint j = 0; j < C; ++j) { s += metal::exp(float(x[base + j])); }
    for (uint j = 0; j < C; ++j) { out[base + j] = metal::exp(float(x[base + j])) / s; }
""",
}


def make_softmax_task(candidate: str = "good") -> KernelTask:
    """Row softmax over the last axis, one thread per row."""
    import mlx.core as mx_

    if candidate not in _SOFTMAX_BODIES:
        raise ValueError(f"unknown softmax candidate {candidate!r}")
    key = f"softmax_{candidate}"
    if key not in _KERNEL_CACHE:
        _KERNEL_CACHE[key] = mx_.fast.metal_kernel(
            name=f"mlxkda_toy_{key}",
            input_names=["x"],
            output_names=["out"],
            source=_SOFTMAX_BODIES[candidate],
        )
    kernel = _KERNEL_CACHE[key]

    def rows(shape) -> int:
        return math.prod(shape[:-1])

    def candidate_fn(x):
        return kernel(
            inputs=[x],
            grid=(rows(x.shape), 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[tuple(x.shape)],
            output_dtypes=[x.dtype],
        )[0]

    def make_inputs(params: Mapping[str, Any], seed: int) -> tuple[Any, ...]:
        return (mx_.random.normal(tuple(params["shape"]), dtype=mx_.float32, key=mx_.random.key(seed)),)

    def candidate_dispatch(params: Mapping[str, Any]) -> DispatchConfig:
        return DispatchConfig(
            kernel_name=f"mlxkda_toy_{key}",
            msl_source=_SOFTMAX_BODIES[candidate],
            grid=(rows(params["shape"]), 1, 1),
            threadgroup=(32, 1, 1),
        )

    return KernelTask(
        name=f"toy_softmax_{candidate}",
        title="Toy row softmax",
        category="toy/softmax",
        upstream_source="mlx-kda tests/_tasks.py (synthetic)",
        reference_fn=softmax_reference,
        baseline_fn=_softmax_baseline,
        candidate_fn=candidate_fn,
        make_inputs=make_inputs,
        workloads=SOFTMAX_WORKLOADS,
        estimate_bytes=lambda p: 2 * 4 * math.prod(p["shape"]),
        estimate_flops=lambda p: 5 * math.prod(p["shape"]),
        atol=1e-5,
        rtol=1e-4,
        candidate_dispatch=candidate_dispatch,
        metadata={
            "variant": candidate,
            "supports_neg_inf_mask": True,
            "mask_arg_index": 0,
            "export": {
                "input_names": ["x"],
                "output_names": ["out"],
                "grid": "rows",
                "output_like": 0,
                "threadgroup": [32, 1, 1],
                "ensure_row_contiguous": True,
            },
        },
    )
