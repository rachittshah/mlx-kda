# Plan: Fast 1-4B and Efficient 4-9B Qwen3.5 Inference on Apple Silicon

## Target Models (December 2026)

Local inference on Apple Silicon in late 2026 centers on hybrid linear-attention architectures where most layers are `GatedDeltaNet` (GDN) rather than quadratic softmax attention:

- **1-4B fast local tier**: `mlx-community/Qwen3.5-0.8B-4bit` (24 layers, 18 GDN, `Hk=16, Hv=16, D=128`), `mlx-community/Qwen3.5-2B-4bit` (24 layers, 18 GDN, `Hk=16, Hv=16, D=128`), and `mlx-community/Qwen3.5-4B-4bit` (32 layers, 24 GDN, `Hk=16, Hv=32, D=128`).
- **4-9B efficient inference tier**: `mlx-community/Qwen3.5-9B-4bit` (32 layers, 24 GDN, `hidden_size=4096`, ~5.04 GB weights) and its December 7, 2026 community fine-tune `kev-9b` / `DeepSeek-V4-Pro-Qwen3.5-9B` sharing the same `qwen3_5` GDN architecture. At ~5.04 GB, 4-bit 9B weights exceed M4 Max's ~36 MB System Level Cache (SLC) by >140x, so every generated token streams weights straight from unified DRAM.
- On the same Apple Silicon machines, `Gemma-4-E2B` and `Gemma-4-E4B` use sliding/global softmax attention, while `Qwen3.5` devotes 75% of its transformer depth (`full_attention_interval = 4`) to constant-state `GatedDeltaNet` blocks.

## Bottleneck Analysis in Stock `mlx-lm 0.32.2`

Inspecting `mlx_lm/models/qwen3_5.py` (`GatedDeltaNet.__call__`, lines 88-207) and `mlx_lm/models/qwen3_next.py` (`Qwen3NextRMSNormGated`) exposes three overhead sources per GDN block on every token:

1. **Four separate input projections (`in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`)**: `in_proj_b` and `in_proj_a` only emit `16` or `32` scalars per token, under-occupying the 32-core M4 Max GPU while paying four separate `quantized_matmul` launches and reading `inputs` four times.
2. **Un-fused pre-recurrence pipeline (~11 MLX ops per GDN layer)**:
   - `mx.concatenate([conv_state, qkv], axis=1)` allocates and copies `[B, K-1+S, C]`.
   - `mx.contiguous(conv_input[:, -(K-1):, :])` makes another copy for `cache[0]`.
   - `nn.silu(self.conv1d(conv_input))` executes depthwise conv1d followed by separate sigmoid + multiply.
   - `mx.split` + `normalize_qk` dispatches two `mx.fast.rms_norm` calls and two scalar multiplications.
   - `mx.sigmoid(b)` and `compute_g(A_log, a, dt_bias)` launch separate elementwise kernels.
   Across 18 or 24 GDN layers, this emits ~200-260 small Metal dispatches and intermediate buffers per generated token.
3. **Un-fused post-recurrence gated RMSNorm (`Qwen3NextRMSNormGated`)**: `mx.fast.rms_norm` followed by `precise_swiglu` reads and writes `out` and `z` separately.

## Architecture Decisions

1. **Fuse GDN `in_proj_qkv + in_proj_z + in_proj_b + in_proj_a` into one matmul, leave Attention QKV and MLP `gate_proj + up_proj` unfused by default**:
   - Measured in isolation on `Qwen3.5-9B-4bit`, fusing `gate_proj + up_proj` (`12288 -> 24576`) regressed `quantized_matmul` + `swiglu` both at decode (`0.562 ms -> 0.710 ms` per layer) and prefill (`27.8 ms -> 34.9 ms` at `S=512`), because `12288` already saturates all 32 GPU cores and slicing `[..., :hidden]` / `[..., hidden:]` breaks contiguous vector loads in `swiglu`.
   - Fusing `in_proj_qkvzba` merges two tiny `16`/`32`-channel projections into one `QuantizedLinear` / `Linear` weight tensor (`in_proj_fused`). At decode (`B * S <= 4`), MLX's `qmv` runs all four projections in a single bit-exact launch. At prefill (`B * S > 4`), zero-copy row slices of the same weight tensor invoke the exact stock tiled `qmm` schedules and feed the zero-copy `_split` Metal kernels, giving `0.0` bit-exact parity across arbitrary prompt lengths with zero extra weight memory.
   - Attention and MLP fusion stay opt-in (`fuse_attention_qkv=False`, `fuse_mlp_gate_up=False`). Passing `fuse_projections=False` leaves all linear modules completely untouched and always uses the `_split` Metal kernels.
2. **Two custom Metal kernels via `mx.fast.metal_kernel` around Apple's `gated_delta_kernel`**:
   - `fused_conv1d_silu_qknorm_step`: one 32-lane SIMD-group per `(b, s, head)` over `2*Hk + Hv` heads, computing the 4-tap depthwise conv directly across `conv_state` and `proj` (no concat allocation), writing `new_conv_state` directly from the `s == S - 1` rows, applying SiLU, doing head-wise L2/RMS norm via `simd_sum`, and emitting `g` and `beta` from lane 0 of each V-head.
   - `fused_rmsnorm_silu_gate`: one 32-lane SIMD-group per `(b, s, v_head)` reading `y` and `proj[..., z_offset:]` in one pass with FP32 norm + `precise_swiglu`.
3. **Exact MLX rounding parity**:
   - Mirror MLX's `Sigmoid` and `LogAddExp` headers and intermediate bf16/fp16 cast points (`conv -> T`, `rms_norm -> T`, `scale * nv -> T`, `a + dt_bias -> TG`, `softplus -> TG`) so unit tests achieve 100% bit-exactness in `bfloat16` while staying within strict `1e-2` (bf16), `1e-3` (fp16), and `1e-4` (fp32) tolerances against a pure FP32 reference.
4. **Adaptive threadgroup sizing and baked constants**:
   - Use `threadgroup=(32, 2, 1)` when `B * S * heads <= 128` (decode `S=1`, expanding from 12-16 threadgroups to 24-32 threadgroups on the 32-core M4 Max) and `(32, 4, 1)` for larger prefill grids.
   - Bake static layer geometry into `constexpr int` constants and pre-resolve kernel handles on `FusedGatedDeltaNet.__init__` so Python graph-build time stays low.

## Verification Gates

1. `test_kernels.py`: 299 parametrized GPU checks across `bfloat16`, `float16`, `float32`, `(Hk, Hv)` in `{(16,16), (16,32)}`, `S` in `{1, 2, 3, 5, 64, 300}`, `B` in `{1, 2}`, with/without state and mask, checking both stock parity and FP32 reference tolerances.
2. `test_qwen35_fast.py`: model-level parity covering 4-bit `QuantizedLinear` weight fusion, 8-layer forward and `S=128` prefill + 64-step decode cache parity (`cache[0]` conv state and `cache[1]` float32 recurrent state) for both `fuse_projections=False` and `fuse_projections=True`, `ArraysCache` left-padding masks and `lengths` fallback accounting (`FALLBACK_STATS`), `self.training` stock fallback, extreme `A_log` overflow non-NaN guard, and `100.0%` greedy decode parity on the real `Qwen3.5-0.8B-4bit` checkpoint.
3. `mlx-kda verify` (5-gate verifier): passes all 5 gates (`accuracy`, `strided`, `canary`, `special_values`, `determinism`) on both `get_task()` and `get_gate_task()`.
4. `benchmark_e2e.py`: Interleaved stock vs patched timing across `0.8B`, `2B`, `4B`, and `9B` 4-bit checkpoints serialized under `gpu_benchmark_lock()`.
