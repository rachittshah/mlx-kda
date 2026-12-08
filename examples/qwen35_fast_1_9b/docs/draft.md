# Design Notes: Fused Metal Kernels for Qwen3.5 GatedDeltaNet

## 1. Kernel 1: `fused_conv1d_silu_qknorm_step`

In `mlx_lm/models/qwen3_5.py`, every GatedDeltaNet layer takes `[B, S, P]` projections and executes a causal depthwise conv1d (`K = 4`), SiLU activation, Q/K head-wise RMS normalization with readout scale folding, `beta = sigmoid(b)`, and `g = exp(-exp(A_log) * softplus(a + dt_bias))`, while rolling `[B, 3, C]` conv state.

### Thread and Memory Mapping

- **Grid**: `(32, 2*Hk + Hv, B * S)`.
- **Threadgroup**: `(32, 2, 1)` when `B * S * (2*Hk + Hv) <= 128` (decode `S = 1`, dispatching 24 or 32 independent threadgroups across the 32-core M4 Max), and `(32, 4, 1)` for larger prefill grids.
- Each 32-lane SIMD-group handles one `(b, s, head)` slice. When `Dk = Dv = 128`, each lane owns `n = 4` contiguous channels `c0 = ch0 + lane * 4`.
- When `P % 4 == 0` and `qkv_offset % 4 == 0` (true for all Qwen3.5 0.8B/2B/4B/9B shapes), the kernel loads and stores `vec<T, 4>` vectors directly from `proj`, `conv_state`, `q`, `k`, `v`, and `new_conv_state`.
- No `mx.concatenate` buffer is ever allocated: for conv tap `j in [0, KW)`, time index `r = s + j - (KW - 1)` reads `conv_state` row `KW - 1 + r` when `r < 0` (or zero when `conv_state is None`), and `proj` row `r` when `r >= 0` (masked to zero if `mask[b, r]` is false).
- Only the SIMD-groups at `s == S - 1` emit `new_conv_state`, handling short prefills (`S < K - 1`) by pulling leading state rows directly from `conv_state`.

### Bit-Exact Rounding Match to Stock MLX

Tiny rounding mismatches inside Q/K normalization or `softplus(a + dt_bias)` can flip greedy tokens over long autoregressive rollouts. We match stock MLX's rounding points directly:

1. Depthwise conv accumulates in `float32` across taps `0..K-1`, then casts `c = static_cast<T>(acc)`.
2. `kda_sigmoid` copies MLX's `Sigmoid` functor (`1 / (1 + metal::precise::exp(metal::abs(x)))`), giving `o = c * kda_sigmoid(c)` in `T`.
3. `normalize_qk` in `mlx-lm` computes `inv = rsqrt(mean(o^2) + eps * inv_scale^2)` via `simd_sum(ss)` in `float32`, casts `static_cast<T>(o * inv)`, then multiplies by `scale = static_cast<T>(inv_scale^2)` (for Q) or `static_cast<T>(inv_scale)` (for K) in `T`.
4. `g` copies MLX's `compute_g`: `ab = static_cast<TG>(a) + static_cast<TG>(dt_bias)` in the promoted dtype `TG` (`float32` if `dt_bias` is float32, `T` if stored in `T`), `sp = kda_logaddexp(ab, TG(0))`, then `exp(-exp(float(A_log)) * float(sp))` in `float32`. When extreme synthetic scaling (`x100`/`x1000` in Gate 4) pushes `exp(A_log)` to `+inf` while `sp` underflows to `0`, the kernel evaluates `exp(float(A_log) + float(a) + float(dt_bias))` instead of producing `inf * 0 = NaN`; normal inputs (`!isinf(ea)`) never enter that branch and stay 100% bit-exact with stock MLX.

Across 299 parametrized test cases in `test_kernels.py` (`bfloat16`, `float16`, `float32`, `S in {1, 2, 3, 5, 64, 300}`, `B in {1, 2}`, with/without state and mask), every single `bfloat16` output matches stock MLX bit-for-bit (`1.000000` exact fraction across all 7 output tensors) and satisfies `atol=1e-2` (bf16), `1e-3` (fp16), and `1e-4` (fp32) against the pure FP32 reference.

## 2. Kernel 2: `fused_rmsnorm_silu_gate`

Replaces `Qwen3NextRMSNormGated(y, z)` (`mx.fast.rms_norm` followed by `precise_swiglu`) in one launch:

- Reads `y` (`[B, S, Hv, Dv]`) and `z` straight from `proj[..., z_offset:]` (or from separate `z_in` in `_split` mode) using `vec<T, 4>` loads when `Dv == 128` and aligned.
- Reduces `y^2` via `simd_sum` across 32 lanes, computes `inv = metal::precise::rsqrt(ss / DV + EPS)`, applies `xn = weight * static_cast<T>(y * inv)`, evaluates `silu(float(z)) * float(xn)` in `float32`, and writes `[B, S, Hv * Dv]` in `T`.

## 3. Why Sibling Projection Fusion Stops at GDN (`in_proj_qkvzba`)

We tested three projection-fusion scopes across real 4-bit Qwen3.5 checkpoints:

1. **Fusing GDN `in_proj_qkv + in_proj_z + in_proj_b + in_proj_a`**: merges four projections (two of which are tiny `16` or `32` row GEMVs) into one `QuantizedLinear` / `Linear` weight tensor (`in_proj_fused`). At decode (`B * S <= 4`, and up to `M = 7`), MLX routes to `qmv` which computes every row independently, so `in_proj_fused` is 100% bit-exact (`neq = 0`) while cutting 4 launches to 1. Starting at `M >= 8` on 9B (`M >= 16` on 0.8B/2B/4B), MLX switches to tiled `qmm` whose different output-tile shapes introduced `0.0156-0.03125` layer-0 diffs that compounded across 32 layers into greedy divergence. `FusedGatedDeltaNet` eliminates that drift cleanly with zero extra weight memory: decode (`B * S <= 4`) runs one fused `in_proj_fused` launch, while prefill (`B * S > 4`) runs zero-copy row slices of the same `in_proj_fused` weights into the zero-copy `_split` Metal kernels, achieving `0.0000` logit and cache diff across all four checkpoints (`0.8B`, `2B`, `4B`, `9B`).
2. **Fusing Attention `q_proj + k_proj + v_proj` (rejected as default)**: slicing `qkv[..., :qo]`, `qkv[..., qo:ko]`, `qkv[..., ko:]` passes non-contiguous views into `q_norm`, `k_norm`, and `transpose`, slowing decode on 0.8B/2B/9B.
3. **Fusing MLP `gate_proj + up_proj` (rejected as default)**: on `Qwen3.5-9B-4bit`, `gate_proj` and `up_proj` already output `12288` rows each. Concatenating them to `24576` slowed isolated `gate+up` (`0.166 ms -> 0.363 ms` at `S=1`, `21.5 ms -> 28.1 ms` at `S=512`), hurt full MLP (`0.562 ms -> 0.710 ms` per layer at `S=1`, `27.8 ms -> 34.9 ms` at `S=512`), and forced strided slices into `swiglu` (`0.020 ms -> 0.030 ms`). Both attention and MLP fusion remain opt-in kwargs on `patch_qwen35_model` for small hidden widths.

## 4. Zero-Copy Split Path (`fuse_projections=False`)

When you want every linear module left untouched (for example, to preserve original parameter names for serialization or LoRA adapters), `patch_qwen35_model(model, fuse_projections=False)` keeps the four separate projections and dispatches `fused_conv1d_silu_qknorm_split` and `fused_rmsnorm_silu_gate_split`, avoiding any `mx.concatenate` projection copy while collapsing ~11 elementwise/conv/norm dispatches per GDN layer into 2 Metal launches.
