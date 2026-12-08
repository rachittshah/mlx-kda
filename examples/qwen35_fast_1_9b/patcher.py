"""Drop-in patcher that swaps fused Metal kernels into an mlx-lm Qwen3.5 model.

Apply it after `mlx_lm.load(...)`:

    model, tokenizer = mlx_lm.load("mlx-community/Qwen3.5-2B-4bit")
    patch_qwen35_model(model)

What changes per GatedDeltaNet layer (18 of 24 or 24 of 32 blocks):
  * in_proj_qkv, in_proj_z, in_proj_b, in_proj_a are consolidated row-wise
    into one `QuantizedLinear` / `Linear` weight tensor (`in_proj_fused`).
    During decode (`B * S <= 4`), all four projections execute in ONE matmul
    launch (where MLX's `qmv` kernel is bit-exact). During prefill (`B * S > 4`),
    zero-copy row slices of the same weight tensor run with exact stock `qmm`
    tile widths, keeping 0.0 bit-exact parity across arbitrary prompt lengths
    with zero extra weight memory.
  * conv state concat, depthwise conv1d, SiLU, q/k/v split, the two q/k RMS
    norms, the scalar multiplies, sigmoid(b) and compute_g become ONE Metal
    launch (`fused_conv1d_silu_qknorm_step` or `_split`).
  * Apple's own `gated_delta_kernel` from mlx-lm still runs the recurrence.
  * Qwen3NextRMSNormGated(out, z) becomes ONE Metal launch
    (`fused_rmsnorm_silu_gate` or `_split`).

When `fuse_projections=False`, the four projections stay separate and the
zero-copy split Metal kernels read `(qkv, b, a)` and `z` directly with no
`mx.concatenate` buffer copy. Attention and MLP projections stay unfused by
default because fusing large `gate_proj + up_proj` (12288+ rows on 4B/9B)
hurts `quantized_matmul` tiling and forces non-contiguous slices into `swiglu`;
both are available via opt-in flags (`fuse_attention_qkv`, `fuse_mlp_gate_up`).

Cache layout is identical to stock: ArraysCache(size=2) with cache[0] the
[B, K-1, conv_dim] conv state and cache[1] the [B, Hv, Dv, Dk] float32
recurrent state, so `mlx_lm.generate`, `stream_generate` and prompt caches
keep working.

The only case that does not use the fused kernels is batched generation
with per-row `cache.lengths` set (mlx-lm BatchGenerator prefill). That path
runs the stock op sequence and is counted in `FALLBACK_STATS` so it can
never be silently mistaken for the fast path.
"""

from __future__ import annotations

from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.activations import swiglu
from mlx_lm.models.base import scaled_dot_product_attention
from mlx_lm.models.gated_delta import gated_delta_kernel, gated_delta_update, normalize_qk

from .kernels import (
    _conv_kernel,
    _conv_split_unchecked,
    _conv_step_unchecked,
    _gate_kernel,
    _gate_unchecked,
    _promoted,
)

# Counts every forward call by path, so tests and benchmarks can prove that
# the fused kernels actually ran (and that nothing fell back).
FALLBACK_STATS: dict[str, int] = {"fused_gdn_calls": 0, "stock_lengths_path": 0}


def reset_stats() -> None:
    for key in FALLBACK_STATS:
        FALLBACK_STATS[key] = 0


# ---------------------------------------------------------------------------
# Projection fusion
# ---------------------------------------------------------------------------


def _linear_signature(m: nn.Module):
    if isinstance(m, nn.QuantizedLinear):
        return (
            "q",
            m.group_size,
            m.bits,
            m.mode,
            m.weight.shape[1],
            m.scales.dtype,
            m.get("biases") is not None,
            "bias" in m,
        )
    if isinstance(m, nn.Linear):
        return ("f", m.weight.shape[1], m.weight.dtype, "bias" in m)
    return None


def fuse_linears(mods: list[nn.Module]) -> Optional[nn.Module]:
    """Concatenate sibling Linear / QuantizedLinear layers along the output axis.

    Returns None if the layers are not all of one compatible kind (same
    quantization mode, bits, group size, input width and bias layout).
    """
    sigs = {_linear_signature(m) for m in mods}
    if len(sigs) != 1 or None in sigs:
        return None
    first = mods[0]
    if isinstance(first, nn.QuantizedLinear):
        gs = first.group_size
        fused = nn.QuantizedLinear(gs, 1, bias=False, group_size=gs, bits=first.bits, mode=first.mode)
        fused.weight = mx.concatenate([m.weight for m in mods], axis=0)
        fused.scales = mx.concatenate([m.scales for m in mods], axis=0)
        if first.get("biases") is not None:
            fused.biases = mx.concatenate([m.biases for m in mods], axis=0)
        else:
            fused.biases = None
    else:
        out_dims = sum(m.weight.shape[0] for m in mods)
        fused = nn.Linear(1, 1, bias=False)
        fused.weight = mx.concatenate([m.weight for m in mods], axis=0)
        assert fused.weight.shape[0] == out_dims
    if "bias" in first:
        fused.bias = mx.concatenate([m.bias for m in mods], axis=0)
    mx.eval(fused.parameters())
    return fused


def _out_dims(m: nn.Module) -> int:
    return int(m.weight.shape[0])


def _call_fused_slice(fused: nn.Module, x: mx.array, start: int, stop: int) -> mx.array:
    """Zero-copy row-sliced linear/quantized_matmul matching the unfused projection bit-for-bit."""
    if isinstance(fused, nn.QuantizedLinear):
        biases = fused.biases[start:stop] if fused.get("biases") is not None else None
        out = mx.quantized_matmul(
            x,
            fused.weight[start:stop],
            scales=fused.scales[start:stop],
            biases=biases,
            transpose=True,
            group_size=fused.group_size,
            bits=fused.bits,
            mode=fused.mode,
        )
    else:
        out = x @ fused.weight[start:stop].T
    if "bias" in fused:
        out = out + fused.bias[start:stop]
    return out


# ---------------------------------------------------------------------------
# Fused GatedDeltaNet
# ---------------------------------------------------------------------------


class FusedGatedDeltaNet(nn.Module):
    """Same math and cache contract as mlx_lm qwen3_5.GatedDeltaNet."""

    # MLX routes M <= 7 to bit-exact qmv; for prefill (M > 4), zero-copy row slices
    # preserve exact stock tiled qmm schedules with zero extra weight memory.
    _FUSED_PROJ_MAX_TOKENS = 4

    def __init__(self, src: nn.Module, fuse_projections: bool = True):
        super().__init__()
        if getattr(src, "sharding_group", None) is not None:
            raise ValueError("patch_qwen35_model does not support tensor-parallel sharded models")
        for attr in (
            "hidden_size",
            "num_v_heads",
            "num_k_heads",
            "head_k_dim",
            "head_v_dim",
            "key_dim",
            "value_dim",
            "conv_kernel_size",
            "layer_norm_epsilon",
            "conv_dim",
        ):
            setattr(self, attr, getattr(src, attr))
        if self.head_k_dim % 32 or self.head_v_dim % 32:
            raise ValueError("fused kernels need head dims that are multiples of 32")
        self.conv1d = src.conv1d
        self.dt_bias = src.dt_bias
        self.A_log = src.A_log
        self.norm = src.norm
        self.out_proj = src.out_proj

        parts = [src.in_proj_qkv, src.in_proj_z, src.in_proj_b, src.in_proj_a]
        widths = [_out_dims(m) for m in parts]
        self.qkv_offset = 0
        self.z_offset = widths[0]
        self.b_offset = widths[0] + widths[1]
        self.a_offset = widths[0] + widths[1] + widths[2]
        self.proj_width = sum(widths)

        fused = fuse_linears(parts) if fuse_projections else None
        self.projections_fused = fused is not None
        if fused is not None:
            self.in_proj_fused = fused
        else:
            self.in_proj_qkv, self.in_proj_z, self.in_proj_b, self.in_proj_a = parts

        # Pre-resolve Metal kernel handles so decode and prefill pay near-zero Python setup.
        kw = self.conv_kernel_size
        hk, hv = self.num_k_heads, self.num_v_heads
        dk, dv = self.head_k_dim, self.head_v_dim
        self._conv_kerns_split = {
            (st, mk): _conv_kernel(st, mk, True, hk, hv, dk, dv, kw, self.conv_dim, 0, 0, 0, 1e-6)
            for st in (False, True)
            for mk in (False, True)
        }
        self._gate_kern_split = _gate_kernel(True, hv, dv, hv * dv, 0, self.norm.eps)
        if self.projections_fused:
            self._conv_kerns_fused = {
                (st, mk): _conv_kernel(
                    st,
                    mk,
                    False,
                    hk,
                    hv,
                    dk,
                    dv,
                    kw,
                    self.proj_width,
                    self.qkv_offset,
                    self.b_offset,
                    self.a_offset,
                    1e-6,
                )
                for st in (False, True)
                for mk in (False, True)
            }
            self._gate_kern_fused = _gate_kernel(False, hv, dv, self.proj_width, self.z_offset, self.norm.eps)
        else:
            self._conv_kerns_fused = None
            self._gate_kern_fused = None

    def _split_projections(self, inputs: mx.array):
        if self.projections_fused:
            f = self.in_proj_fused
            return (
                _call_fused_slice(f, inputs, self.qkv_offset, self.z_offset),
                _call_fused_slice(f, inputs, self.z_offset, self.b_offset),
                _call_fused_slice(f, inputs, self.b_offset, self.a_offset),
                _call_fused_slice(f, inputs, self.a_offset, self.proj_width),
            )
        return (
            self.in_proj_qkv(inputs),
            self.in_proj_z(inputs),
            self.in_proj_b(inputs),
            self.in_proj_a(inputs),
        )

    def _stock_path(self, qkv, z, b, a, mask, cache, *, is_lengths: bool = False):
        """Stock op sequence for batched per-row lengths, training, or CPU fallback."""
        if is_lengths:
            FALLBACK_STATS["stock_lengths_path"] += 1
        B, S, _ = qkv.shape
        z = z.reshape(B, S, self.num_v_heads, self.head_v_dim)
        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros((B, self.conv_kernel_size - 1, self.conv_dim), dtype=qkv.dtype)
        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)
        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        if cache is not None:
            n_keep = self.conv_kernel_size - 1
            if getattr(cache, "lengths", None) is not None:
                ends = mx.clip(cache.lengths, 0, S)
                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
            else:
                cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
        conv_out = nn.silu(self.conv1d(conv_input))
        q, k, v = [
            t.reshape(B, S, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
            )
        ]
        state = cache[1] if cache is not None else None
        q, k = normalize_qk(q, k, inv_scale=self.head_k_dim**-0.5, eps=1e-6)
        out, state = gated_delta_update(
            q, k, v, a, b, self.A_log, self.dt_bias, state, mask, use_kernel=not self.training
        )
        if cache is not None:
            cache[1] = state
            cache.advance(S)
        out = self.norm(out, z)
        return self.out_proj(out.reshape(B, S, -1))

    def __call__(self, inputs: mx.array, mask: Optional[mx.array] = None, cache: Optional[Any] = None):
        B, S, _ = inputs.shape
        use_lengths = cache is not None and getattr(cache, "lengths", None) is not None
        use_metal = not self.training and mx.metal.is_available() and mx.default_device() == mx.gpu

        if use_lengths or not use_metal:
            qkv, z, b, a = self._split_projections(inputs)
            return self._stock_path(qkv, z, b, a, mask, cache, is_lengths=use_lengths)

        conv_state = cache[0] if cache is not None else None
        if self.projections_fused and B * S <= self._FUSED_PROJ_MAX_TOKENS:
            proj = self.in_proj_fused(inputs)
            FALLBACK_STATS["fused_gdn_calls"] += 1
            kern = self._conv_kerns_fused[(conv_state is not None, mask is not None)]
            q, k, v, g, beta, new_conv_state = _conv_step_unchecked(
                kern,
                proj,
                conv_state,
                self.conv1d.weight,
                self.A_log,
                self.dt_bias,
                mask,
                _promoted(proj.dtype, self.dt_bias.dtype),
                self.num_k_heads,
                self.num_v_heads,
                self.head_k_dim,
                self.head_v_dim,
                self.conv_kernel_size - 1,
                self.conv_dim,
            )
            z_src = proj
            gate_kern = self._gate_kern_fused
        else:
            qkv, z, b, a = self._split_projections(inputs)
            FALLBACK_STATS["fused_gdn_calls"] += 1
            kern = self._conv_kerns_split[(conv_state is not None, mask is not None)]
            q, k, v, g, beta, new_conv_state = _conv_split_unchecked(
                kern,
                qkv,
                b,
                a,
                conv_state,
                self.conv1d.weight,
                self.A_log,
                self.dt_bias,
                mask,
                _promoted(qkv.dtype, self.dt_bias.dtype),
                self.num_k_heads,
                self.num_v_heads,
                self.head_k_dim,
                self.head_v_dim,
                self.conv_kernel_size - 1,
                self.conv_dim,
            )
            z_src = z.reshape(B, S, self.num_v_heads, self.head_v_dim)
            gate_kern = self._gate_kern_split

        state = cache[1] if cache is not None else None
        if state is None:
            state = mx.zeros((B, self.num_v_heads, self.head_v_dim, self.head_k_dim), dtype=mx.float32)

        # Apple's recurrence kernel from mlx-lm, unchanged.
        out, state = gated_delta_kernel(q, k, v, g, beta, state, mask)

        if cache is not None:
            cache[0] = new_conv_state
            cache[1] = state
            cache.advance(S)

        out = _gate_unchecked(gate_kern, out, z_src, self.norm.weight)
        return self.out_proj(out)


# ---------------------------------------------------------------------------
# Optional fused attention q/k/v and MLP gate/up projections
# ---------------------------------------------------------------------------


class FusedQKVAttention(nn.Module):
    """Qwen3NextAttention with q_proj/k_proj/v_proj computed by one matmul."""

    def __init__(self, src: nn.Module, fused: nn.Module):
        super().__init__()
        self.num_key_value_heads = src.num_key_value_heads
        self.num_attention_heads = src.num_attention_heads
        self.head_dim = src.head_dim
        self.scale = src.scale
        self.qkv_proj = fused
        self.q_width = _out_dims(src.q_proj)
        self.k_width = _out_dims(src.k_proj)
        self.o_proj = src.o_proj
        self.q_norm = src.q_norm
        self.k_norm = src.k_norm
        self.rope = src.rope

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None, cache: Optional[Any] = None):
        B, L, _ = x.shape
        qkv = self.qkv_proj(x)
        qo, ko = self.q_width, self.q_width + self.k_width
        queries, gate = mx.split(qkv[..., :qo].reshape(B, L, self.num_attention_heads, -1), 2, axis=-1)
        gate = gate.reshape(B, L, -1)
        keys, values = qkv[..., qo:ko], qkv[..., ko:]

        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(keys.reshape(B, L, self.num_key_value_heads, -1)).transpose(0, 2, 1, 3)
        values = values.reshape(B, L, self.num_key_value_heads, -1).transpose(0, 2, 1, 3)

        if cache is not None:
            queries = self.rope(queries, offset=cache.offset)
            keys = self.rope(keys, offset=cache.offset)
            keys, values = cache.update_and_fetch(keys, values)
        else:
            queries = self.rope(queries)
            keys = self.rope(keys)

        output = scaled_dot_product_attention(queries, keys, values, cache=cache, scale=self.scale, mask=mask)
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output * mx.sigmoid(gate))


class FusedGateUpMLP(nn.Module):
    """Qwen3NextMLP with gate_proj/up_proj computed by one matmul."""

    def __init__(self, src: nn.Module, fused: nn.Module):
        super().__init__()
        self.gate_up_proj = fused
        self.hidden = _out_dims(src.gate_proj)
        self.down_proj = src.down_proj

    def __call__(self, x: mx.array) -> mx.array:
        h = self.gate_up_proj(x)
        return self.down_proj(swiglu(h[..., : self.hidden], h[..., self.hidden :]))


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _text_layers(model: nn.Module):
    if hasattr(model, "language_model"):
        return model.language_model.model.layers
    return model.model.layers


def patch_qwen35_model(
    model: nn.Module,
    fuse_projections: bool = True,
    fuse_attention_qkv: bool = False,
    fuse_mlp_gate_up: bool = False,
) -> dict[str, int]:
    """Patch an mlx_lm qwen3_5 Model (or TextModel) in place. Returns a summary."""
    summary = {
        "layers": 0,
        "gdn_layers_patched": 0,
        "gdn_projections_fused": 0,
        "attention_layers": 0,
        "attention_qkv_fused": 0,
        "mlp_gate_up_fused": 0,
    }
    for layer in _text_layers(model):
        summary["layers"] += 1
        if getattr(layer, "is_linear", False):
            if isinstance(layer.linear_attn, FusedGatedDeltaNet):
                raise ValueError("model is already patched")
            new = FusedGatedDeltaNet(layer.linear_attn, fuse_projections=fuse_projections)
            new.train(layer.linear_attn.training)
            layer.linear_attn = new
            summary["gdn_layers_patched"] += 1
            summary["gdn_projections_fused"] += int(new.projections_fused)
        else:
            summary["attention_layers"] += 1
            attn = layer.self_attn
            if fuse_attention_qkv and hasattr(attn, "q_proj"):
                fused = fuse_linears([attn.q_proj, attn.k_proj, attn.v_proj])
                if fused is not None:
                    layer.self_attn = FusedQKVAttention(attn, fused)
                    summary["attention_qkv_fused"] += 1
        mlp = layer.mlp
        if fuse_mlp_gate_up and hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj") and not hasattr(mlp, "switch_mlp"):
            fused = fuse_linears([mlp.gate_proj, mlp.up_proj])
            if fused is not None:
                layer.mlp = FusedGateUpMLP(mlp, fused)
                summary["mlp_gate_up_fused"] += 1
    mx.clear_cache()
    return summary
