"""Tests for the fused Qwen3.5 GatedDeltaNet path.

Covers kernel accuracy against a pure float32 reference, split vs fused
projection kernel parity, full-model forward parity (bf16, fp16, and 4-bit
QuantizedLinear models), prefill + decode cache parity for both GatedDeltaNet
cache slots, multi-step autoregressive token equivalence through mlx-lm's own
generate_step, the batched mask / lengths paths, and (when the checkpoint is
in the local Hugging Face cache) greedy decode parity on the real
mlx-community/Qwen3.5-0.8B-4bit weights.

Run: pytest examples/qwen35_fast_1_9b
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parents[1] / "src"))

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.generate import generate_step
from mlx_lm.models import qwen3_5
from mlx_lm.models.cache import ArraysCache, make_prompt_cache

from qwen35_fast_1_9b import kernels
from qwen35_fast_1_9b.patcher import (
    FALLBACK_STATS,
    FusedGatedDeltaNet,
    fuse_linears,
    patch_qwen35_model,
    reset_stats,
)

TOL = {mx.bfloat16: 1e-2, mx.float16: 1e-3, mx.float32: 1e-4}
REAL_REPO = "mlx-community/Qwen3.5-0.8B-4bit"


def tiny_config(hk=4, hv=8, d=128, layers=8, hidden=512):
    return {
        "model_type": "qwen3_5",
        "hidden_size": hidden,
        "intermediate_size": 2 * hidden,
        "num_hidden_layers": layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "rms_norm_eps": 1e-6,
        "vocab_size": 2048,
        "linear_num_key_heads": hk,
        "linear_num_value_heads": hv,
        "linear_key_head_dim": d,
        "linear_value_head_dim": d,
        "linear_conv_kernel_dim": 4,
        "full_attention_interval": 4,
        "tie_word_embeddings": False,
        "rope_parameters": {
            "type": "default",
            "mrope_section": [11, 11, 10],
            "rope_theta": 100000,
            "partial_rotary_factor": 0.25,
        },
    }


def build_pair(dtype=mx.bfloat16, quantize=False, seed=0, fuse_projections=True, **cfg):
    """Return (stock, patched) eval-mode models sharing identical weights."""
    mx.random.seed(seed)
    args = qwen3_5.ModelArgs.from_dict(tiny_config(**cfg))
    stock = qwen3_5.Model(args)
    params = [
        (k, v if k.endswith("A_log") else v.astype(dtype)) for k, v in tree_flatten(stock.parameters())
    ]
    stock.update(tree_unflatten(params))
    if quantize:
        nn.quantize(stock, group_size=64, bits=4)
    stock.eval()
    mx.eval(stock.parameters())

    patched = qwen3_5.Model(args)
    if quantize:
        nn.quantize(patched, group_size=64, bits=4)
    patched.update(stock.parameters())
    patched.eval()
    summary = patch_qwen35_model(patched, fuse_projections=fuse_projections)
    return stock, patched, summary


def assert_close(a, b, dtype, what=""):
    tol = TOL[dtype]
    a_np = np.array(a.astype(mx.float32))
    b_np = np.array(b.astype(mx.float32))
    np.testing.assert_allclose(a_np, b_np, atol=tol, rtol=tol, err_msg=what)


# ---------------------------------------------------------------------------
# Kernel accuracy against the float32 reference and split-input parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("S", [1, 4, 77])
def test_conv_qknorm_kernel_vs_fp32_reference(dtype, S):
    mx.random.seed(7)
    B, hk, hv, d = 2, 16, 32, 128
    C = 2 * hk * d + hv * d
    P = C + hv * d + 2 * hv
    proj = (0.5 * mx.random.normal((B, S, P))).astype(dtype)
    state = (0.5 * mx.random.normal((B, 3, C))).astype(dtype)
    w = (0.3 * mx.random.normal((C, 4, 1))).astype(dtype)
    A_log = mx.log(mx.random.uniform(1.0, 16.0, (hv,)))
    dt_bias = mx.random.uniform(0.0, 1.0, (hv,)).astype(dtype)
    kw = dict(
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=d,
        head_v_dim=d,
        qkv_offset=0,
        b_offset=C + hv * d,
        a_offset=C + hv * d + hv,
    )
    got = kernels.fused_conv1d_silu_qknorm_step(proj, state, w, A_log, dt_bias, **kw)
    ref = kernels.reference_conv1d_silu_qknorm_fp32(proj, state, w, A_log, dt_bias, **kw)
    for name, g, r in zip(["q", "k", "v", "g", "beta", "conv_state"], got, ref):
        assert g.shape == r.shape, name
        assert_close(g, r, dtype, name)

    qkv = mx.contiguous(proj[..., :C])
    b_in = mx.contiguous(proj[..., C + hv * d : C + hv * d + hv])
    a_in = mx.contiguous(proj[..., C + hv * d + hv :])
    split_got = kernels.fused_conv1d_silu_qknorm_split(
        qkv,
        b_in,
        a_in,
        state,
        w,
        A_log,
        dt_bias,
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=d,
        head_v_dim=d,
    )
    for name, g, sg in zip(["q", "k", "v", "g", "beta", "conv_state"], got, split_got):
        assert mx.array_equal(g, sg).item(), f"split mismatch {name}"


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_rmsnorm_gate_kernel_vs_fp32_reference(dtype):
    mx.random.seed(11)
    B, S, hv, d = 2, 9, 32, 128
    P = 3 * hv * d
    z_off = hv * d
    y = mx.random.normal((B, S, hv, d)).astype(dtype)
    proj = mx.random.normal((B, S, P)).astype(dtype)
    w = (1 + 0.1 * mx.random.normal((d,))).astype(dtype)
    got = kernels.fused_rmsnorm_silu_gate(y, proj, w, z_offset=z_off, eps=1e-6)
    ref = kernels.reference_rmsnorm_silu_gate_fp32(y, proj, w, z_offset=z_off, eps=1e-6)
    assert got.shape == (B, S, hv * d)
    assert_close(got.reshape(ref.shape), ref, dtype)

    z_in = mx.contiguous(proj[..., z_off : z_off + hv * d].reshape(B, S, hv, d))
    split_got = kernels.fused_rmsnorm_silu_gate_split(y, z_in, w, eps=1e-6)
    assert mx.array_equal(got, split_got).item()


# ---------------------------------------------------------------------------
# Projection fusion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("quantize", [False, True])
def test_fuse_linears_decode_exact_and_prefill_close(quantize):
    mx.random.seed(3)
    mods = [nn.Linear(512, n, bias=False) for n in (1024, 256, 8, 8)]
    for m in mods:
        m.weight = m.weight.astype(mx.bfloat16)
    if quantize:
        mods = [nn.QuantizedLinear.from_linear(m, group_size=64, bits=4) for m in mods]
    fused = fuse_linears(mods)
    assert fused is not None

    # Decode S=1..4 (qmv / small-M) is bit-exact.
    for S in (1, 4):
        x = mx.random.normal((1, S, 512)).astype(mx.bfloat16)
        ref = mx.concatenate([m(x) for m in mods], axis=-1)
        assert mx.array_equal(fused(x), ref).item()

    # Prefill S=33 (tiled qmm/gemm) stays within 1 bf16 ULP (< 1e-3).
    x = mx.random.normal((1, 33, 512)).astype(mx.bfloat16)
    ref = mx.concatenate([m(x) for m in mods], axis=-1)
    got = fused(x)
    diff = np.abs(np.array(got.astype(mx.float32)) - np.array(ref.astype(mx.float32)))
    assert diff.max() < 1e-3


def test_fuse_linears_rejects_mixed_quantization():
    a = nn.QuantizedLinear.from_linear(nn.Linear(512, 64, bias=False), group_size=64, bits=4)
    b = nn.QuantizedLinear.from_linear(nn.Linear(512, 64, bias=False), group_size=64, bits=8)
    assert fuse_linears([a, b]) is None


# ---------------------------------------------------------------------------
# Whole model
# ---------------------------------------------------------------------------


def test_patch_preserves_every_layer():
    stock, patched, summary = build_pair(quantize=True)
    assert summary["layers"] == len(stock.layers) == len(patched.layers) == 8
    assert summary["gdn_layers_patched"] == 6
    assert summary["gdn_projections_fused"] == 6
    assert summary["attention_layers"] == 2
    assert summary["attention_qkv_fused"] == 0
    assert summary["mlp_gate_up_fused"] == 0
    assert all(isinstance(l.linear_attn, FusedGatedDeltaNet) for l in patched.layers if l.is_linear)
    with pytest.raises(ValueError):
        patch_qwen35_model(patched)


MODEL_CASES = [
    pytest.param(mx.bfloat16, False, {}, id="bf16"),
    pytest.param(mx.float16, False, {}, id="fp16"),
    pytest.param(mx.bfloat16, True, {}, id="4bit-bf16"),
    pytest.param(mx.bfloat16, True, {"hk": 4, "hv": 4, "d": 64}, id="4bit-bf16-d64"),
]


@pytest.mark.parametrize("fuse_projections", [False, True])
@pytest.mark.parametrize("dtype,quantize,cfg", MODEL_CASES)
def test_full_forward_parity_kernels(fuse_projections, dtype, quantize, cfg):
    """Fused Metal kernels across all 8 layers match stock in both split and fused-projection modes."""
    stock, patched, _ = build_pair(dtype, quantize, fuse_projections=fuse_projections, **cfg)
    x = mx.random.randint(0, 2048, (2, 37))
    reset_stats()
    assert_close(patched(x), stock(x), dtype, "logits")
    assert FALLBACK_STATS["fused_gdn_calls"] == 6
    assert FALLBACK_STATS["stock_lengths_path"] == 0


@pytest.mark.parametrize("dtype,quantize,cfg", MODEL_CASES)
def test_single_gdn_layer_parity_fused_projections(dtype, quantize, cfg):
    """Single FusedGatedDeltaNet with fused projections matches stock within strict dtype tolerance."""
    stock, patched, _ = build_pair(dtype, quantize, fuse_projections=True, **cfg)
    gdn_s = stock.layers[0].linear_attn
    gdn_p = patched.layers[0].linear_attn
    hdim = tiny_config(**cfg)["hidden_size"]

    # Decode S=1 is bit-exact even with 4-bit fused projections.
    x1 = (0.5 * mx.random.normal((2, 1, hdim))).astype(dtype)
    cs, cp = ArraysCache(2), ArraysCache(2)
    reset_stats()
    assert_close(gdn_p(x1, None, cp), gdn_s(x1, None, cs), dtype, "single GDN S=1")
    assert_close(cp[1], cs[1], dtype, "single GDN S=1 state")
    assert mx.array_equal(cp[0], cs[0]).item()

    # Prefill S=37 uses zero-copy row slices and matches stock bit-for-bit in bf16/4-bit.
    x37 = (0.5 * mx.random.normal((2, 37, hdim))).astype(dtype)
    cs2, cp2 = ArraysCache(2), ArraysCache(2)
    assert_close(gdn_p(x37, None, cp2), gdn_s(x37, None, cs2), dtype, "single GDN S=37")
    assert mx.array_equal(cp2[0], cs2[0]).item()
    assert FALLBACK_STATS["fused_gdn_calls"] == 2


@pytest.mark.parametrize("fuse_projections", [False, True])
@pytest.mark.parametrize("dtype,quantize,cfg", MODEL_CASES)
def test_prefill_then_decode_cache_parity(fuse_projections, dtype, quantize, cfg):
    """S=128 prefill, then 64 S=1 decode steps; both modes match stock on logits and all caches."""
    stock, patched, _ = build_pair(dtype, quantize, seed=1, fuse_projections=fuse_projections, **cfg)
    cs, cp = make_prompt_cache(stock), make_prompt_cache(patched)
    x = mx.random.randint(0, 2048, (1, 128))
    reset_stats()
    for step in range(65):
        ls, lp = stock(x, cache=cs), patched(x, cache=cp)
        assert_close(lp, ls, dtype, f"logits step {step}")
        x = mx.argmax(ls[:, -1:], axis=-1)
    assert FALLBACK_STATS["fused_gdn_calls"] == 6 * 65
    for i, (a, b) in enumerate(zip(cs, cp)):
        if isinstance(a, ArraysCache):
            assert a[0].shape == b[0].shape and a[0].dtype == b[0].dtype
            assert mx.array_equal(a[0], b[0]).item(), f"conv state layer {i}"
            assert a[1].dtype == b[1].dtype == mx.float32
            assert_close(b[1], a[1], dtype, f"recurrent state layer {i}")
        else:
            assert a.offset == b.offset == 128 + 64
            assert_close(b.keys[..., : a.offset, :], a.keys[..., : a.offset, :], dtype, f"keys layer {i}")


@pytest.mark.parametrize("fuse_projections", [False, True])
@pytest.mark.parametrize("quantize", [False, True])
def test_autoregressive_token_equivalence(fuse_projections, quantize):
    stock, patched, _ = build_pair(mx.bfloat16, quantize, seed=2, fuse_projections=fuse_projections)
    prompt = mx.random.randint(0, 2048, (48,))
    greedy = lambda l: mx.argmax(l, axis=-1)  # noqa: E731
    s = [int(t) for t, _ in generate_step(prompt, stock, max_tokens=64, sampler=greedy)]
    p = [int(t) for t, _ in generate_step(prompt, patched, max_tokens=64, sampler=greedy)]
    match = sum(a == b for a, b in zip(s, p)) / len(s)
    assert len(s) == len(p) == 64
    assert match == 1.0, f"greedy token match {match}"


def test_conv_extreme_alog_overflow_no_nan():
    """Guard against exp(A_log)=inf * softplus(a+dt_bias)=0 -> NaN under extreme input scaling."""
    hk, hv, d = 16, 16, 128
    C = 2 * hk * d + hv * d
    P = C + hv * d + 2 * hv
    proj = mx.zeros((1, 4, P), dtype=mx.bfloat16)
    proj[:, :, C + hv * d + hv :] = -100.0
    state = mx.zeros((1, 3, C), dtype=mx.bfloat16)
    w = mx.zeros((C, 4, 1), dtype=mx.bfloat16)
    A_log = mx.full((hv,), 260.0, dtype=mx.float32)
    dt_bias = mx.full((hv,), 12.0, dtype=mx.bfloat16)
    kw = dict(
        num_k_heads=hk,
        num_v_heads=hv,
        head_k_dim=d,
        head_v_dim=d,
        qkv_offset=0,
        b_offset=C + hv * d,
        a_offset=C + hv * d + hv,
    )
    got = kernels.fused_conv1d_silu_qknorm_step(proj, state, w, A_log, dt_bias, **kw)
    ref = kernels.reference_conv1d_silu_qknorm_fp32(proj, state, w, A_log, dt_bias, **kw)
    mx.eval(got, ref)
    assert mx.all(mx.isfinite(got[3])).item(), f"g produced non-finite: {got[3]}"
    assert_close(got[3], ref[3], mx.float32, "extreme A_log g")


def test_training_mode_uses_differentiable_stock_path():
    stock, fused = _gdn_pair(fuse_projections=True)
    stock.train(True)
    fused.train(True)
    x = (0.5 * mx.random.normal((1, 8, 512))).astype(mx.bfloat16)
    reset_stats()
    y_s = stock(x)
    y_f = fused(x)
    mx.eval(y_s, y_f)
    assert FALLBACK_STATS["fused_gdn_calls"] == 0
    assert_close(y_f, y_s, mx.bfloat16, "training forward")


# ---------------------------------------------------------------------------
# Batched paths (mask from left padding, per-row lengths)
# ---------------------------------------------------------------------------


def _gdn_pair(dtype=mx.bfloat16, fuse_projections=True):
    mx.random.seed(5)
    args = qwen3_5.TextModelArgs.from_dict(tiny_config())
    stock = qwen3_5.GatedDeltaNet(args)
    stock.update(
        tree_unflatten([(k, v if k.endswith("A_log") else v.astype(dtype)) for k, v in tree_flatten(stock.parameters())])
    )
    stock.eval()
    mx.eval(stock.parameters())
    fused = FusedGatedDeltaNet(copy.copy(stock), fuse_projections=fuse_projections)
    fused.eval()
    return stock, fused


@pytest.mark.parametrize("fuse_projections", [False, True])
def test_left_padding_mask_runs_fused_and_matches(fuse_projections):
    stock, fused = _gdn_pair(fuse_projections=fuse_projections)
    x = mx.random.normal((2, 12, 512)).astype(mx.bfloat16)
    ca, cb = ArraysCache(2, left_padding=[3, 0]), ArraysCache(2, left_padding=[3, 0])
    mask = ca.make_mask(12)
    reset_stats()
    assert_close(fused(x, mask, cb), stock(x, mask, ca), mx.bfloat16, "masked prefill")
    assert FALLBACK_STATS == {"fused_gdn_calls": 1, "stock_lengths_path": 0}
    assert_close(cb[1], ca[1], mx.bfloat16, "masked recurrent state")
    assert mx.array_equal(cb[0], ca[0]).item()


def test_lengths_path_is_counted_and_matches():
    stock, fused = _gdn_pair(fuse_projections=True)
    x = mx.random.normal((2, 12, 512)).astype(mx.bfloat16)
    ca, cb = ArraysCache(2), ArraysCache(2)
    ca.prepare(lengths=[12, 7])
    cb.prepare(lengths=[12, 7])
    mask = ca.make_mask(12)
    reset_stats()
    assert_close(fused(x, mask, cb), stock(x, mask, ca), mx.bfloat16, "lengths prefill")
    assert FALLBACK_STATS == {"fused_gdn_calls": 0, "stock_lengths_path": 1}
    assert mx.array_equal(cb[0], ca[0]).item()


# ---------------------------------------------------------------------------
# Real checkpoint (skipped when not in the local Hugging Face cache)
# ---------------------------------------------------------------------------


def _cached(repo):
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(repo, local_files_only=True)
    except Exception:
        return None


@pytest.mark.skipif(_cached(REAL_REPO) is None, reason=f"{REAL_REPO} not in local HF cache")
def test_real_qwen35_08b_greedy_parity():
    import mlx_lm

    path = _cached(REAL_REPO)
    stock, tok = mlx_lm.load(path)
    patched, _ = mlx_lm.load(path)
    summary = patch_qwen35_model(patched, fuse_projections=True)
    assert summary["layers"] == 24 and summary["gdn_layers_patched"] == 18
    msgs = [
        {
            "role": "user",
            "content": "Explain in plain English how a steam locomotive turns burning coal into motion. Use three short paragraphs.",
        }
    ]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False)
    assert len(prompt) >= 33
    greedy = lambda l: mx.argmax(l, axis=-1)  # noqa: E731
    reset_stats()
    s = [int(t) for t, _ in generate_step(mx.array(prompt), stock, max_tokens=96, sampler=greedy)]
    p = [int(t) for t, _ in generate_step(mx.array(prompt), patched, max_tokens=96, sampler=greedy)]
    # generate_step runs prompt[:-1] prefill + prompt[-1:] step + 96 decode steps = 98 calls/layer.
    assert FALLBACK_STATS["fused_gdn_calls"] == 18 * 98 and FALLBACK_STATS["stock_lengths_path"] == 0
    match = sum(a == b for a, b in zip(s, p)) / len(s)
    text = tok.decode(p)
    print(f"\n[Qwen3.5-0.8B-4bit] greedy match {match:.4f}\n{text}")
    assert match == 1.0
    assert sum(c.isalpha() for c in text) > 100 and "steam" in text.lower()
