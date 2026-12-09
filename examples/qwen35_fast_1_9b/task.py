"""mlx-kda KernelTask contract for Qwen3.5 GatedDeltaNet fused Metal kernels."""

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
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mlx_kda.contract import DispatchConfig, KernelTask, WorkloadSpec  # noqa: E402

if __package__:
    from .kernels import (
        _HEADER,
        _build_conv_msl,
        fused_conv1d_silu_qknorm_step,
        fused_rmsnorm_silu_gate,
        reference_conv1d_silu_qknorm_fp32,
        reference_rmsnorm_silu_gate_fp32,
        stock_conv1d_silu_qknorm,
        stock_rmsnorm_silu_gate,
    )
else:
    from qwen35_fast_1_9b.kernels import (  # noqa: E402
        _HEADER,
        _build_conv_msl,
        fused_conv1d_silu_qknorm_step,
        fused_rmsnorm_silu_gate,
        reference_conv1d_silu_qknorm_fp32,
        reference_rmsnorm_silu_gate_fp32,
        stock_conv1d_silu_qknorm,
        stock_rmsnorm_silu_gate,
    )

_DTYPE_MAP = {
    "bfloat16": mx.bfloat16,
    "float16": mx.float16,
    "float32": mx.float32,
}


def _unpack_conv_dims(
    proj: mx.array, conv_weight: mx.array, A_log: mx.array
) -> tuple[int, int, int, int, int, int, int]:
    """Derive (hk, hv, dk, dv, qkv_offset, b_offset, a_offset) from tensor shapes."""
    hv = int(A_log.shape[0])
    C = int(conv_weight.shape[0])
    dk = 128
    dv = 128
    hk = (C - hv * dv) // (2 * dk)
    if 2 * hk * dk + hv * dv != C:
        raise ValueError(f"cannot infer hk from C={C}, hv={hv}, dk={dk}, dv={dv}")
    qkv_offset = 0
    b_offset = C + hv * dv
    a_offset = b_offset + hv
    if proj.shape[-1] < a_offset + hv:
        raise ValueError(f"proj width {proj.shape[-1]} smaller than expected {a_offset + hv}")
    return hk, hv, dk, dv, qkv_offset, b_offset, a_offset


def _conv_make_inputs(params: Mapping[str, Any], seed: int) -> tuple[mx.array, ...]:
    dtype = _DTYPE_MAP[params.get("dtype", "bfloat16")]
    B = int(params["B"])
    S = int(params["S"])
    hk = int(params["hk"])
    hv = int(params["hv"])
    dk = int(params.get("dk", 128))
    dv = int(params.get("dv", 128))
    K = int(params.get("K", 4))
    C = 2 * hk * dk + hv * dv
    P = C + hv * dv + 2 * hv

    k1, k2, k3, k4, k5 = mx.random.split(mx.random.key(seed), 5)
    proj = (mx.random.normal((B, S, P), key=k1) * 0.5).astype(dtype)
    conv_state = (mx.random.normal((B, K - 1, C), key=k2) * 0.5).astype(dtype)
    conv_weight = (mx.random.normal((C, K, 1), key=k3) * 0.3).astype(dtype)
    A_log = mx.log(mx.random.uniform(1.0, 16.0, (hv,), key=k4))
    dt_bias = mx.random.uniform(shape=(hv,), key=k5).astype(dtype)
    mx.eval(proj, conv_state, conv_weight, A_log, dt_bias)
    return (proj, conv_state, conv_weight, A_log, dt_bias)


def _conv_call(fn, proj, conv_state, conv_weight, A_log, dt_bias):
    hk, hv, dk, dv, qkv_off, b_off, a_off = _unpack_conv_dims(proj, conv_weight, A_log)
    return fn(
        proj,
        conv_state,
        conv_weight,
        A_log,
        dt_bias,
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=dk,
        head_v_dim=dv,
        qkv_offset=qkv_off,
        b_offset=b_off,
        a_offset=a_off,
    )


def _conv_ref(proj, conv_state, conv_weight, A_log, dt_bias):
    return _conv_call(reference_conv1d_silu_qknorm_fp32, proj, conv_state, conv_weight, A_log, dt_bias)


def _conv_base(proj, conv_state, conv_weight, A_log, dt_bias):
    return _conv_call(stock_conv1d_silu_qknorm, proj, conv_state, conv_weight, A_log, dt_bias)


def _conv_cand(proj, conv_state, conv_weight, A_log, dt_bias):
    return _conv_call(fused_conv1d_silu_qknorm_step, proj, conv_state, conv_weight, A_log, dt_bias)


def _conv_bytes(params: Mapping[str, Any]) -> int:
    B, S = int(params["B"]), int(params["S"])
    hk, hv = int(params["hk"]), int(params["hv"])
    dk, dv = int(params.get("dk", 128)), int(params.get("dv", 128))
    K = int(params.get("K", 4))
    elem = 2 if params.get("dtype", "bfloat16") in ("bfloat16", "float16") else 4
    C = 2 * hk * dk + hv * dv
    # Reads: proj qkv/b/a + conv_state + conv_weight + A_log/dt_bias
    read_bytes = (B * S * (C + 2 * hv) + B * (K - 1) * C + C * K) * elem + 2 * hv * 4
    # Writes: q, k, v, beta, new_conv_state (elem) + g (float32)
    write_bytes = (B * S * (C + hv) + B * (K - 1) * C) * elem + B * S * hv * 4
    return read_bytes + write_bytes


def _conv_flops(params: Mapping[str, Any]) -> int:
    B, S = int(params["B"]), int(params["S"])
    hk, hv = int(params["hk"]), int(params["hv"])
    dk, dv = int(params.get("dk", 128)), int(params.get("dv", 128))
    K = int(params.get("K", 4))
    C = 2 * hk * dk + hv * dv
    # 2*K FLOPs per conv element + ~4 SiLU + ~5 QK-norm per Q/K + ~10 gate ops per v-head
    return B * S * (C * (2 * K + 4) + 2 * hk * dk * 5 + hv * 10)


def _conv_dispatch(params: Mapping[str, Any]) -> DispatchConfig:
    B, S = int(params["B"]), int(params["S"])
    hk, hv = int(params["hk"]), int(params["hv"])
    dk, dv = int(params.get("dk", 128)), int(params.get("dv", 128))
    K = int(params.get("K", 4))
    C = 2 * hk * dk + hv * dv
    P = C + hv * dv + 2 * hv
    msl, _ = _build_conv_msl(
        has_state=True,
        has_mask=False,
        split_inputs=False,
        hk=hk,
        hv=hv,
        dk=dk,
        dv=dv,
        kw=K,
        p_stride=P,
        qkv_off=0,
        b_off=C + hv * dv,
        a_off=C + hv * dv + hv,
        eps=1e-6,
    )
    n_heads = 2 * hk + hv
    tg_y = 2 if B * S * n_heads <= 128 else 4
    return DispatchConfig(
        kernel_name="qwen35_conv_0",
        msl_source=msl,
        msl_header=_HEADER,
        grid=(32, n_heads, B * S),
        threadgroup=(32, tg_y, 1),
        is_body_only=True,
    )


WORKLOADS = [
    WorkloadSpec(
        name="qwen35_2b_decode",
        params={"B": 1, "S": 1, "hk": 16, "hv": 16, "dk": 128, "dv": 128, "K": 4, "dtype": "bfloat16"},
        description="Qwen3.5-0.8B/2B GatedDeltaNet decode step (S=1)",
    ),
    WorkloadSpec(
        name="qwen35_2b_prefill",
        params={"B": 1, "S": 512, "hk": 16, "hv": 16, "dk": 128, "dv": 128, "K": 4, "dtype": "bfloat16"},
        description="Qwen3.5-0.8B/2B GatedDeltaNet prefill (S=512)",
    ),
    WorkloadSpec(
        name="qwen35_4b_9b_decode",
        params={"B": 1, "S": 1, "hk": 16, "hv": 32, "dk": 128, "dv": 128, "K": 4, "dtype": "bfloat16"},
        description="Qwen3.5-4B/9B & kev-9b GatedDeltaNet decode step (S=1)",
    ),
    WorkloadSpec(
        name="qwen35_4b_9b_prefill",
        params={"B": 1, "S": 512, "hk": 16, "hv": 32, "dk": 128, "dv": 128, "K": 4, "dtype": "bfloat16"},
        description="Qwen3.5-4B/9B & kev-9b GatedDeltaNet prefill (S=512)",
    ),
    WorkloadSpec(
        name="holdout_batch_odd_seq",
        params={"B": 2, "S": 17, "hk": 16, "hv": 32, "dk": 128, "dv": 128, "K": 4, "dtype": "bfloat16"},
        description="Unseen batch/odd-seq holdout for anti-reward-hacking gate",
        is_holdout=True,
    ),
    WorkloadSpec(
        name="holdout_batch4_decode",
        params={"B": 4, "S": 1, "hk": 16, "hv": 16, "dk": 128, "dv": 128, "K": 4, "dtype": "bfloat16"},
        description="Unseen batch=4 decode holdout",
        is_holdout=True,
    ),
]


def get_task() -> KernelTask:
    """Return the primary KernelTask for mlx-kda profile / verify."""
    return KernelTask(
        name="qwen35_conv_silu_qknorm",
        title="Qwen3.5 GatedDeltaNet Fused Conv1d + SiLU + QK-Norm + Gate Prep",
        category="mlx-lm/linear-attention",
        upstream_source="ml-explore/mlx-lm: mlx_lm/models/qwen3_5.py (GatedDeltaNet.__call__)",
        reference_fn=_conv_ref,
        baseline_fn=_conv_base,
        candidate_fn=_conv_cand,
        make_inputs=_conv_make_inputs,
        workloads=WORKLOADS,
        estimate_bytes=_conv_bytes,
        estimate_flops=_conv_flops,
        atol=1e-2,
        rtol=1e-2,
        candidate_dispatch=_conv_dispatch,
        metadata={
            "models": ["Qwen3.5-0.8B-4bit", "Qwen3.5-2B-4bit", "Qwen3.5-4B-4bit", "Qwen3.5-9B-4bit", "kev-9b"],
            "mlx_lm_version": "0.32.2",
        },
    )


def _gate_make_inputs(params: Mapping[str, Any], seed: int) -> tuple[mx.array, ...]:
    dtype = _DTYPE_MAP[params.get("dtype", "bfloat16")]
    B, S = int(params["B"]), int(params["S"])
    hk, hv = int(params["hk"]), int(params["hv"])
    dk, dv = int(params.get("dk", 128)), int(params.get("dv", 128))
    C = 2 * hk * dk + hv * dv
    P = C + hv * dv + 2 * hv
    k1, k2, k3 = mx.random.split(mx.random.key(seed), 3)
    y = (mx.random.normal((B, S, hv, dv), key=k1) * 0.5).astype(dtype)
    proj = (mx.random.normal((B, S, P), key=k2) * 0.5).astype(dtype)
    w = (1.0 + 0.1 * mx.random.normal((dv,), key=k3)).astype(dtype)
    mx.eval(y, proj, w)
    return (y, proj, w)


def _gate_z_off(y: mx.array, proj: mx.array) -> int:
    hv, dv = y.shape[2], y.shape[3]
    return int(proj.shape[-1]) - hv * dv - 2 * hv


def _gate_ref(y, proj, w):
    return reference_rmsnorm_silu_gate_fp32(y, proj, w, z_offset=_gate_z_off(y, proj), eps=1e-6)


def _gate_base(y, proj, w):
    return stock_rmsnorm_silu_gate(y, proj, w, z_offset=_gate_z_off(y, proj), eps=1e-6)


def _gate_cand(y, proj, w):
    return fused_rmsnorm_silu_gate(y, proj, w, z_offset=_gate_z_off(y, proj), eps=1e-6)


def get_gate_task() -> KernelTask:
    """Return the companion KernelTask for fused_rmsnorm_silu_gate."""
    return KernelTask(
        name="qwen35_rmsnorm_silu_gate",
        title="Qwen3.5 GatedDeltaNet Fused RMSNormGated + Precise SwiGLU",
        category="mlx-lm/normalization",
        upstream_source="ml-explore/mlx-lm: mlx_lm/models/qwen3_next.py (Qwen3NextRMSNormGated)",
        reference_fn=_gate_ref,
        baseline_fn=_gate_base,
        candidate_fn=_gate_cand,
        make_inputs=_gate_make_inputs,
        workloads=WORKLOADS,
        estimate_bytes=lambda p: (3 * int(p["B"]) * int(p["S"]) * int(p["hv"]) * int(p.get("dv", 128)) + int(p.get("dv", 128))) * 2,
        estimate_flops=lambda p: int(p["B"]) * int(p["S"]) * int(p["hv"]) * int(p.get("dv", 128)) * 9,
        atol=1e-2,
        rtol=1e-2,
    )
