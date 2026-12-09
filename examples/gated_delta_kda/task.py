"""mlx-kda KernelTask contract for Vector-Gated DeltaNet / KDA."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping

import mlx.core as mx

_HERE = Path(__file__).resolve().parent
_EXAMPLES = _HERE.parent
_SRC = _HERE.parents[1] / "src"
if str(_EXAMPLES) not in sys.path:
    sys.path.insert(0, str(_EXAMPLES))
try:
    from mlx_kda.contract import DispatchConfig, KernelTask, WorkloadSpec  # noqa: E402
except ImportError:  # pragma: no cover
    if str(_SRC) not in sys.path:
        sys.path.append(str(_SRC))
    from mlx_kda.contract import DispatchConfig, KernelTask, WorkloadSpec  # noqa: E402

if __package__:
    from .baseline import baseline_gated_delta, make_inputs, reference_gated_delta
    from .kernels import build_dispatch_msl, gated_delta_kda
else:
    from gated_delta_kda.baseline import (  # noqa: E402
        baseline_gated_delta,
        make_inputs,
        reference_gated_delta,
    )
    from gated_delta_kda.kernels import build_dispatch_msl, gated_delta_kda  # noqa: E402

_MSL_DTYPE = {"float32": "float", "float16": "half", "bfloat16": "bfloat16_t"}


def _elem_bytes(dtype: Any) -> int:
    name = str(dtype).replace("mlx.core.", "")
    return 4 if name == "float32" else 2


def estimate_bytes(params: Mapping[str, Any]) -> int:
    B = int(params["B"])
    T = int(params["T"])
    Hk = int(params["Hk"])
    Hv = int(params["Hv"])
    Dk = int(params["Dk"])
    Dv = int(params["Dv"])
    eb = _elem_bytes(params.get("dtype", "bfloat16"))
    gb = _elem_bytes(params.get("g_dtype", "float32"))
    sb = _elem_bytes(params.get("state_dtype", "float32"))
    vec_gate = bool(params.get("vector_gate", True))
    masked = bool(params.get("masked", False))

    qk = 2 * B * T * Hk * Dk * eb
    vy = 2 * B * T * Hv * Dv * eb
    g_bytes = B * T * Hv * (Dk if vec_gate else 1) * gb
    beta_bytes = B * T * Hv * eb
    state_rw = 2 * B * Hv * Dv * Dk * sb
    mask_bytes = (B * T) if masked else 0
    return qk + vy + g_bytes + beta_bytes + state_rw + mask_bytes


def estimate_flops(params: Mapping[str, Any]) -> int:
    B = int(params["B"])
    T = int(params["T"])
    Hv = int(params["Hv"])
    Dk = int(params["Dk"])
    Dv = int(params["Dv"])
    # Per active step and head: decay (Dv*Dk) + kv (2*Dv*Dk) + delta (2*Dv)
    # + state update (2*Dv*Dk) + output projection (2*Dv*Dk) = 7*Dv*Dk + 2*Dv.
    return B * T * Hv * (7 * Dv * Dk + 2 * Dv)


def _make_special_inputs(params: Mapping[str, Any], seed: int) -> list[tuple[str, tuple[Any, ...]]]:
    """Special-value cases tailored to the DeltaNet Householder recurrence.

    The state transition matrix is ``g * (I - beta * k k^T)``, which is stable
    when ``g in (0, 1]`` and ``beta * ||k||^2 <= 2`` (guaranteed in models by
    ``normalize_qk``). Scaling ``q, v, state`` by 100x / 1000x tests large
    magnitudes without triggering ``(-10^6)^T`` exponential blowup; we also
    test tiny ``1e-4`` scaling and ``g=1, beta=2`` boundary values.
    """
    inputs = make_inputs(params, seed)
    q, k, v, g, beta, state, mask = inputs
    cases: list[tuple[str, tuple[Any, ...]]] = []

    cases.append((
        "zeros",
        (
            mx.zeros_like(q),
            mx.zeros_like(k),
            mx.zeros_like(v),
            mx.zeros_like(g),
            mx.zeros_like(beta),
            mx.zeros_like(state),
            mask,
        ),
    ))
    for scale in (100.0, 1000.0):
        if all(
            float(mx.max(mx.abs(x.astype(mx.float32))).item()) * scale < float(mx.finfo(x.dtype).max)
            for x in (q, v, state)
            if x.size > 0
        ):
            cases.append((
                f"x{int(scale)}_qvs",
                (
                    (q.astype(mx.float32) * scale).astype(q.dtype),
                    k,
                    (v.astype(mx.float32) * scale).astype(v.dtype),
                    g,
                    beta,
                    (state.astype(mx.float32) * scale).astype(state.dtype),
                    mask,
                ),
            ))
    cases.append((
        "tiny_1e4",
        (
            (q.astype(mx.float32) * 1e-4).astype(q.dtype),
            (k.astype(mx.float32) * 1e-4).astype(k.dtype),
            (v.astype(mx.float32) * 1e-4).astype(v.dtype),
            g,
            beta,
            (state.astype(mx.float32) * 1e-4).astype(state.dtype),
            mask,
        ),
    ))
    cases.append((
        "gate_boundaries",
        (q, k, v, mx.ones_like(g), mx.full(beta.shape, 2.0, dtype=beta.dtype), state, mask),
    ))
    mx.eval([x for _, tup in cases for x in tup if x is not None])
    return cases


def _candidate_dispatch(params: Mapping[str, Any]) -> DispatchConfig:
    B = int(params["B"])
    T = int(params["T"])
    Hk = int(params["Hk"])
    Hv = int(params["Hv"])
    Dk = int(params["Dk"])
    Dv = int(params["Dv"])
    dtype = str(params.get("dtype", "bfloat16"))
    g_dtype = str(params.get("g_dtype", "float32"))
    state_dtype = str(params.get("state_dtype", "float32"))
    vec_gate = bool(params.get("vector_gate", True))
    masked = bool(params.get("masked", False))
    fn_name, msl, grid, tg = build_dispatch_msl(
        B, T, Hk, Hv, Dk, Dv, dtype=dtype, g_dtype=g_dtype, state_dtype=state_dtype,
        vector_gate=vec_gate, masked=masked,
    )
    return DispatchConfig(
        kernel_name=fn_name,
        msl_source=msl,
        grid=grid,
        threadgroup=tg,
        is_body_only=False,
    )


def _baseline_dispatch(params: Mapping[str, Any]) -> DispatchConfig:
    B = int(params["B"])
    T = int(params["T"])
    Hk = int(params["Hk"])
    Hv = int(params["Hv"])
    Dk = int(params["Dk"])
    Dv = int(params["Dv"])
    in_t = _MSL_DTYPE[str(params.get("dtype", "bfloat16"))]
    g_t = _MSL_DTYPE[str(params.get("g_dtype", "float32"))]
    st_t = _MSL_DTYPE[str(params.get("state_dtype", "float32"))]
    vec_gate = bool(params.get("vector_gate", True))
    masked = bool(params.get("masked", False))
    fn_name = f"gated_delta_step{'_vec' if vec_gate else ''}{'_mask' if masked else ''}_inspect"
    mask_cond = "mask[b_idx * T + t]" if masked else "true"
    g_setup = "auto g_ = g + (b_idx * T * Hv + hv_idx) * Dk;" if vec_gate else "auto g_ = g + b_idx * T * Hv;"
    g_acc = "g_[s_idx]" if vec_gate else "g_[hv_idx]"
    g_adv = "g_ += Hv * Dk;" if vec_gate else "g_ += Hv;"
    mask_param = ",\n  const device bool* mask [[buffer(7)]]" if masked else ""
    out_idx = 8 if masked else 7
    msl = f"""#include <metal_stdlib>
using namespace metal;
typedef bfloat bfloat16_t;
using InT = {in_t};
using StT = {st_t};
constant int Dk = {Dk};
constant int Dv = {Dv};
constant int Hk = {Hk};
constant int Hv = {Hv};

[[kernel]] void {fn_name}(
  const device InT* q [[buffer(0)]],
  const device InT* k [[buffer(1)]],
  const device InT* v [[buffer(2)]],
  const device {g_t}* g [[buffer(3)]],
  const device InT* beta [[buffer(4)]],
  const device StT* state_in [[buffer(5)]],
  const constant int& T [[buffer(6)]]{mask_param},
  device InT* y [[buffer({out_idx})]],
  device StT* state_out [[buffer({out_idx + 1})]],
  uint3 thread_position_in_grid [[thread_position_in_grid]],
  uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
  uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;
        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        y += b_idx * T * Hv * Dv + hv_idx * Dv;
        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;
        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;
        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {{
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = static_cast<float>(i_state[s_idx]);
        }}
        {g_setup}
        auto beta_ = beta + b_idx * T * Hv;
        for (int t = 0; t < T; ++t) {{
          if ({mask_cond}) {{
            float kv_mem = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {{
              auto s_idx = n_per_t * dk_idx + i;
              state[i] = state[i] * {g_acc};
              kv_mem += state[i] * k_[s_idx];
            }}
            kv_mem = simd_sum(kv_mem);
            auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];
            float out = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {{
              auto s_idx = n_per_t * dk_idx + i;
              state[i] = state[i] + k_[s_idx] * delta;
              out += state[i] * q_[s_idx];
            }}
            out = simd_sum(out);
            if (thread_index_in_simdgroup == 0) {{
              y[dv_idx] = static_cast<InT>(out);
            }}
          }} else {{
            y[dv_idx] = static_cast<InT>(0);
          }}
          q_ += Hk * Dk; k_ += Hk * Dk; v_ += Hv * Dv; y += Hv * Dv;
          {g_adv}
          beta_ += Hv;
        }}
        for (int i = 0; i < n_per_t; ++i) {{
          auto s_idx = n_per_t * dk_idx + i;
          o_state[s_idx] = static_cast<StT>(state[i]);
        }}
}}
"""
    return DispatchConfig(
        kernel_name=fn_name,
        msl_source=msl,
        grid=(32, Dv, B * Hv),
        threadgroup=(32, 4, 1),
        is_body_only=False,
    )


WORKLOADS = [
    WorkloadSpec(
        name="decode_b1_t1",
        params={"B": 1, "T": 1, "Hk": 4, "Hv": 16, "Dk": 128, "Dv": 128, "dtype": "bfloat16", "vector_gate": True, "masked": False},
        description="Single-token decode (Qwen3.5 / Kimi-Linear 16-head vector GDN)",
    ),
    WorkloadSpec(
        name="decode_b4_t1",
        params={"B": 4, "T": 1, "Hk": 8, "Hv": 32, "Dk": 128, "Dv": 128, "dtype": "bfloat16", "vector_gate": True, "masked": False},
        description="Batched decode B=4 Hv=32 (16 MB state traffic, DRAM-bandwidth bound)",
    ),
    WorkloadSpec(
        name="prefill_t64",
        params={"B": 1, "T": 64, "Hk": 4, "Hv": 16, "Dk": 128, "Dv": 128, "dtype": "bfloat16", "vector_gate": True, "masked": False},
        description="Short prompt prefill T=64 with vector gate",
    ),
    WorkloadSpec(
        name="prefill_t256",
        params={"B": 1, "T": 256, "Hk": 4, "Hv": 16, "Dk": 128, "Dv": 128, "dtype": "bfloat16", "vector_gate": True, "masked": False},
        description="Medium prompt prefill T=256 with vector gate",
    ),
    WorkloadSpec(
        name="holdout_dk64_t37_masked",
        params={"B": 2, "T": 37, "Hk": 2, "Hv": 8, "Dk": 64, "Dv": 64, "dtype": "bfloat16", "vector_gate": True, "masked": True},
        description="Holdout: Dk=64, Dv=64, odd T=37 with batched left-padding mask",
        is_holdout=True,
    ),
    WorkloadSpec(
        name="holdout_dv100_odd",
        params={"B": 1, "T": 19, "Hk": 2, "Hv": 4, "Dk": 128, "Dv": 100, "dtype": "bfloat16", "vector_gate": True, "masked": True},
        description="Holdout: non-power-of-two Dv=100 tail row handling with mask",
        is_holdout=True,
    ),
    WorkloadSpec(
        name="holdout_dk256_gqa8",
        params={"B": 2, "T": 16, "Hk": 1, "Hv": 8, "Dk": 256, "Dv": 96, "dtype": "float16", "vector_gate": True, "masked": False},
        description="Holdout: Dk=256, Dv=96, GQA 8:1, float16",
        is_holdout=True,
    ),
]


def get_task() -> KernelTask:
    """Return the KernelTask contract for mlx-kda verify and profile."""
    return KernelTask(
        name="gated_delta_kda",
        title="Vector-Gated DeltaNet / Kimi Delta Attention (KDA)",
        category="mlx-lm/linear-attention",
        upstream_source="ml-explore/mlx-lm: mlx_lm/models/gated_delta.py (_make_gated_delta_kernel vectorized=True)",
        reference_fn=reference_gated_delta,
        baseline_fn=baseline_gated_delta,
        candidate_fn=gated_delta_kda,
        make_inputs=make_inputs,
        workloads=WORKLOADS,
        estimate_bytes=estimate_bytes,
        estimate_flops=estimate_flops,
        atol=1e-3,
        rtol=1e-2,
        baseline_dispatch=_baseline_dispatch,
        candidate_dispatch=_candidate_dispatch,
        metadata={
            "models": ["Kimi-Linear", "Qwen3.5-0.8B/2B/4B/9B", "kev-9b"],
            "mlx_lm_version": "0.32.2",
            "make_special_inputs": _make_special_inputs,
        },
    )
