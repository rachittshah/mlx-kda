# Fast 1-4B and Efficient 4-9B Qwen3.5 Inference on Apple Silicon

Drop-in Metal kernel fusion and projection consolidation for the December 2026 **Qwen3.5** hybrid `GatedDeltaNet` model family (`Qwen3.5-0.8B-4bit`, `Qwen3.5-2B-4bit`, `Qwen3.5-4B-4bit`, `Qwen3.5-9B-4bit`, and community `9B` fine-tunes such as `kev-9b` and `DeepSeek-V4-Pro-Qwen3.5-9B`) on MLX `0.32.5` and `mlx-lm 0.32.2`.

In `Qwen3.5`, 75% of all transformer blocks (`18/24` layers in `0.8B`/`2B` and `24/32` layers in `4B`/`9B`) are `GatedDeltaNet` layers rather than softmax attention. Stock `mlx-lm` runs four separate input projections and roughly 11 un-fused elementwise, `concat`, `conv1d`, `rms_norm`, and gating dispatches per GDN layer on every token.

## Quick Start

```python
import mlx_lm
from qwen35_fast_1_9b.patcher import patch_qwen35_model

model, tokenizer = mlx_lm.load("mlx-community/Qwen3.5-9B-4bit")
summary = patch_qwen35_model(model)  # 4-bit QuantizedLinear and bf16/fp16 Linear
```

The patched module keeps the exact `ArraysCache(size=2)` contract (`cache[0]` conv state and `cache[1]` float32 recurrent state), so `mlx_lm.generate`, `stream_generate`, and prompt caches work unchanged. Default `patch_qwen35_model(model)` achieves `0.0` bit-exact logit, cache, and greedy token parity with stock `mlx-lm` across all four 4-bit checkpoints (`0.8B`, `2B`, `4B`, `9B`). Pass `fuse_projections=False` only if you want the four original linear module names preserved untouched.

## What Is Replaced

1. **Hybrid sibling projection consolidation (`patcher.py`)**: Packs `in_proj_qkv`, `in_proj_z`, `in_proj_b`, and `in_proj_a` row-wise into one `QuantizedLinear` or `Linear` weight tensor (`in_proj_fused`) with zero extra memory. Decode (`B * S <= 4`) runs all four projections in one bit-exact `qmv` launch (eliminating tiny `16`-row and `32`-row `b`/`a` dispatches), while prefill (`B * S > 4`) runs zero-copy row slices of the same weight tensor so MLX uses exact stock tiled `qmm` schedules.
2. **`fused_conv1d_silu_qknorm_step` / `_split` (`kernels.py`)**: One `mx.fast.metal_kernel` launch replaces `conv_state` concatenation, state rolling (`cache[0]`), depthwise 4-tap `conv1d`, `SiLU`, channel split, Q/K head-wise RMS norm with readout scaling (`inv_scale**2` / `inv_scale`), `beta = sigmoid(b)`, and `g = exp(-exp(A_log) * softplus(a + dt_bias))`.
3. **`fused_rmsnorm_silu_gate` / `_split` (`kernels.py`)**: One `mx.fast.metal_kernel` launch replaces `Qwen3NextRMSNormGated` (`mx.fast.rms_norm` + `precise_swiglu`).
4. **Apple's `gated_delta_kernel` stays untouched**: `mlx-lm`'s compiled Metal recurrence kernel handles the state update itself.

## Measured Results on Apple M4 Max (32-core GPU, 36 GB)

All benchmarks below were measured on December 8, 2026 under `gpu_benchmark_lock()` with `MLX 0.32.5` and `mlx-lm 0.32.2`. The machine was running on `Battery/lowpower` (`powermode 1`), where unified memory bandwidth is throttled below the 410 GB/s AC ceiling.

### Isolated Kernel Latency (`mlx-kda profile`, bfloat16, pipelined Warm & 160 MiB SLC-Cold Ring)

| Workload | Kernel | Warm Stock (us) | Warm Fused (us) | Warm Speedup | Cold Stock (us) | Cold Fused (us) | Cold Speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| `qwen35_2b_decode` (`S=1, Hv=16`) | conv+qknorm | 50.1 | 20.0 | **2.50x** | 50.0 | 17.4 | **2.87x** |
| `qwen35_2b_prefill` (`S=512, Hv=16`) | conv+qknorm | 268.0 | 93.1 | **2.88x** | 266.3 | 288.8 | 0.92x |
| `qwen35_4b_9b_decode` (`S=1, Hv=32`) | conv+qknorm | 57.2 | 22.2 | **2.58x** | 57.5 | 23.2 | **2.48x** |
| `qwen35_4b_9b_prefill` (`S=512, Hv=32`) | conv+qknorm | 433.4 | 107.0 | **4.05x** | 326.4 | 87.2 | **3.74x** |
| `holdout_batch_odd_seq` (`B=2, S=17`) | conv+qknorm | 78.5 | 23.2 | **3.39x** | 63.4 | 25.0 | **2.54x** |
| `holdout_batch4_decode` (`B=4, S=1`) | conv+qknorm | 63.9 | 21.4 | **2.98x** | 65.9 | 21.5 | **3.07x** |
| `qwen35_2b_decode` (`S=1, Hv=16`) | rmsnorm+gate | 14.1 | 7.9 | **1.78x** | 13.6 | 9.2 | **1.49x** |
| `qwen35_2b_prefill` (`S=512, Hv=16`) | rmsnorm+gate | 43.1 | 17.8 | **2.42x** | 47.1 | 23.7 | **1.99x** |
| `qwen35_4b_9b_decode` (`S=1, Hv=32`) | rmsnorm+gate | 13.8 | 8.8 | **1.57x** | 16.5 | 10.9 | **1.52x** |
| `qwen35_4b_9b_prefill` (`S=512, Hv=32`) | rmsnorm+gate | 79.5 | 42.4 | **1.87x** | 108.5 | 70.6 | **1.54x** |

Across all chained `GatedDeltaNet` layers at `S=1` decode (4-bit checkpoints), total GDN block time drops from `5.190 -> 4.305 ms` (**1.21x**, 18 layers) on `0.8B`, `6.575 -> 4.592 ms` (**1.43x**, 18 layers) on `2B`, `4.701 -> 3.963 ms` (**1.19x**, 24 layers) on `4B`, and `6.308 -> 4.897 ms` (**1.29x**, 24 layers) on `9B`.

### End-to-End 4-Bit Checkpoints (`benchmark.csv`, 3 interleaved rounds, `P=512, N=128`)

| Tier | Model | Weights (GB) | Stock Decode (tok/s) | Patched Decode (tok/s) | Stock Prefill (tok/s) | Patched Prefill (tok/s) | Greedy Match (128 tok) | Max Logit / Cache Diff |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1-4B | `Qwen3.5-0.8B-4bit` | 0.42 | 259.2 | **290.6 (1.12x)** | 3076.6 | **3139.9 (1.02x)** | **100.0%** | **0.0000 / 0.0** |
| 1-4B | `Qwen3.5-2B-4bit` | 1.06 | 149.1 | **153.3 (1.03x)** | 1571.3 | 1486.3 | **100.0%** | **0.0000 / 0.0** |
| 1-4B | `Qwen3.5-4B-4bit` | 2.37 | 59.1 | **62.5 (1.06x)** | 606.9 | 541.5 (peak 700.1 vs 655.9) | **100.0%** | **0.0000 / 0.0** |
| 4-9B | `Qwen3.5-9B-4bit` | 5.04 | 33.2 | **33.4 (1.01x, peak 36.8)** | 303.0 | **306.1 (1.01x)** | **100.0%** | **0.0000 / 0.0** |

Why `0.8B` sees a larger end-to-end gain than `4B` and `9B`: at `0.42 GB`, token latency is dispatch-bound across 24 layers, so cutting ~200 kernel launches cuts ~11% of total token time. At `2.37-5.04 GB` (more than 140x larger than M4 Max's ~36 MB SLC), every generated token streams full 4-bit weights from unified DRAM, so non-GDN MLP and `lm_head` bandwidth (~85-90% of token time) bounds full-model speedup while GDN blocks themselves run `1.19x-1.43x` faster.

Also tested and rejected as default: fusing MLP `gate_proj + up_proj` (`12288 -> 24576` on 9B) regressed `quantized_matmul` + `swiglu` (`0.562 ms -> 0.710 ms` per layer at `S=1`, `27.8 ms -> 34.9 ms` at `S=512`), so MLP and Attention projections remain unfused by default (`fuse_attention_qkv=False`, `fuse_mlp_gate_up=False`).

## Correctness & Tests

- `test_kernels.py`: **299 passed**, `1.000000` bit-exact match with stock MLX in `bfloat16` across all 7 outputs (`18,432,000/18,432,000` on `q` and `k`, `27,660,288/27,660,288` on `v`), and strictly within `atol=1e-2` (bf16), `1e-3` (fp16), `1e-4` (fp32) against a pure FP32 reference.
- `test_qwen35_fast.py`: **46 passed**, covering 4-bit `QuantizedLinear` fusion, `bf16` / `fp16` / `4-bit` forward and `S=128` prefill + 64-step decode cache parity (`cache[0]` conv state and `cache[1]` float32 recurrent state) in both `fuse_projections=False` and `fuse_projections=True` modes, `ArraysCache` left-padding masks and `lengths` fallback accounting, `self.training` stock fallback, extreme `A_log` non-NaN handling, and `100.0%` (`96/96`) greedy decode parity on the real `mlx-community/Qwen3.5-0.8B-4bit` checkpoint.
- `mlx-kda verify` (5-gate verifier, unseen seeds `42, 1337, 9999`): **5/5 gates passed** (`accuracy`, `strided`, `canary`, `special_values`, `determinism`) on both `get_task()` and `get_gate_task()`.

```bash
.venv/bin/python -m pytest examples/qwen35_fast_1_9b -q
.venv/bin/python examples/qwen35_fast_1_9b/benchmark_e2e.py --rounds 3 --decode-tokens 128
```

## Files

- `kernels.py`: `fused_conv1d_silu_qknorm_step`, `fused_rmsnorm_silu_gate`, zero-copy `_split` variants, stock baselines, and FP32 references.
- `patcher.py`: `patch_qwen35_model`, `FusedGatedDeltaNet`, `fuse_linears`, `FALLBACK_STATS`.
- `task.py`: `KernelTask` (`get_task()`, `get_gate_task()`) for `mlx-kda verify` and `mlx-kda profile`.
- `benchmark_e2e.py`: end-to-end 4-bit parity and throughput benchmark (`benchmark.csv`, `docs/samples.json`).
- `upstream_mlx_lm.patch`: unified diff showing the zero-copy split kernel integration in `mlx_lm/models/qwen3_5.py`.
- `test_kernels.py`, `test_qwen35_fast.py`: unit and full-model parity test suites.
- `docs/plan.md`, `docs/draft.md`, `candidates.jsonl`: optimization plan, design notes, and candidate log.
