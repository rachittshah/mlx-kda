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

The patched module keeps the exact `ArraysCache(size=2)` contract (`cache[0]` conv state and `cache[1]` float32 recurrent state), so `mlx_lm.generate`, `stream_generate`, and prompt caches work unchanged. For strict `0.0`-diff 4-bit prefill parity, pass `fuse_projections=False` to run the zero-copy split-input Metal kernels without altering `quantized_matmul` output widths.

## What Is Replaced

1. **Sibling input projection fusion (`patcher.py`)**: Concatenates the four `GatedDeltaNet` input projections (`in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`) row-wise into one `QuantizedLinear` or `Linear` matmul (`in_proj_fused`), eliminating tiny `16`-row and `32`-row `b`/`a` dispatches.
2. **`fused_conv1d_silu_qknorm_step` (`kernels.py`)**: One `mx.fast.metal_kernel` launch replaces `conv_state` concatenation, state rolling (`cache[0]`), depthwise 4-tap `conv1d`, `SiLU`, channel split, Q/K head-wise RMS norm with readout scaling (`inv_scale**2` / `inv_scale`), `beta = sigmoid(b)`, and `g = exp(-exp(A_log) * softplus(a + dt_bias))`.
3. **`fused_rmsnorm_silu_gate` (`kernels.py`)**: One `mx.fast.metal_kernel` launch replaces `Qwen3NextRMSNormGated` (`mx.fast.rms_norm` + `precise_swiglu`), reading `z` straight from the fused projection output.
4. **Apple's `gated_delta_kernel` stays untouched**: `mlx-lm`'s compiled Metal recurrence kernel handles the state update itself.

## Measured Results on Apple M4 Max (32-core GPU, 36 GB)

All benchmarks below were measured on December 8, 2026 under `gpu_benchmark_lock()` with `MLX 0.32.5` and `mlx-lm 0.32.2`. The machine was running on `Battery/lowpower` (`powermode 1`), where unified memory bandwidth is throttled below the 410 GB/s AC ceiling.

### Isolated Kernel Latency (bfloat16, SLC-cold >= 201 MB ring)

| Workload | Kernel | Warm Stock (us) | Warm Fused (us) | Warm Speedup | Cold Stock (us) | Cold Fused (us) | Cold Speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| `qwen35_2b_decode` (`S=1, Hv=16`) | conv+qknorm | 55.4 | 25.3 | **2.19x** | 243.3 | 177.0 | **1.37x** |
| `qwen35_2b_prefill` (`S=512, Hv=16`) | conv+qknorm | 333.4 | 149.3 | **2.23x** | 411.2 | 215.9 | **1.91x** |
| `qwen35_4b_9b_decode` (`S=1, Hv=32`) | conv+qknorm | 65.2 | 28.8 | **2.26x** | 238.2 | 183.0 | **1.30x** |
| `qwen35_4b_9b_prefill` (`S=512, Hv=32`) | conv+qknorm | 482.0 | 186.4 | **2.59x** | 451.3 | 231.8 | **1.95x** |
| `holdout_batch_odd_seq` (`B=2, S=17`) | conv+qknorm | 164.8 | 91.5 | **1.80x** | 242.5 | 153.9 | **1.58x** |
| `holdout_batch4_decode` (`B=4, S=1`) | conv+qknorm | 75.0 | 30.9 | **2.43x** | 260.0 | 168.4 | **1.54x** |
| `qwen35_2b_decode` (`S=1, Hv=16`) | rmsnorm+gate | 16.7 | 12.1 | **1.38x** | 140.7 | 129.7 | **1.09x** |
| `qwen35_2b_prefill` (`S=512, Hv=16`) | rmsnorm+gate | 171.3 | 110.5 | **1.55x** | 244.3 | 183.9 | **1.33x** |
| `qwen35_4b_9b_prefill` (`S=512, Hv=32`) | rmsnorm+gate | 129.0 | 87.6 | **1.47x** | 190.5 | 161.1 | **1.18x** |

Across 18 chained `GatedDeltaNet` layers of `Qwen3.5-2B-4bit`, total GDN block time drops from `2.10 ms` to `1.54 ms` at `S=1` (**1.36x**) and from `107.02 ms` to `97.79 ms` at `S=512` (**1.09x**).

### End-to-End 4-Bit Checkpoints (`benchmark.csv`, 5 interleaved rounds)

| Tier | Model | Weights (GB) | Stock Decode (tok/s) | Patched Decode (tok/s) | Stock Prefill (tok/s) | Patched Prefill (tok/s) | TF Argmax Agree (65 steps) | Max Logit Diff |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1-4B | `Qwen3.5-0.8B-4bit` | 0.42 | 114.1 | **145.0 (1.27x)** | 2725.6 | **3460.9 (1.27x)** | 96.9% | 0.3438 |
| 1-4B | `Qwen3.5-2B-4bit` | 1.06 | 82.8 | 81.8 (peak 119.1 vs 94.4) | 648.8 | **659.7 (1.02x)** | 100.0% | 0.3125 |
| 1-4B | `Qwen3.5-4B-4bit` | 2.37 | 42.7 | 42.6 (peak 45.0 vs 43.5) | 295.9 | 289.1 | 98.5% | 0.3242 |
| 4-9B | `Qwen3.5-9B-4bit` | 5.04 | 32.8 | **33.9 (1.03x)** | 251.3 | 242.7 | 96.9% | 0.3125 |

Why 0.8B sees a much larger end-to-end gain than 4B and 9B: at 0.42 GB, token latency is dispatch-bound across 24 layers, so cutting ~200 kernel launches saves ~21% of token time. At 2.37-5.04 GB (more than 140x larger than M4 Max's ~36 MB SLC), every generated token streams full 4-bit weights from unified DRAM, so non-GDN MLP and `lm_head` bandwidth (~85-90% of token time) bounds full-model speedup while GDN blocks themselves run ~1.36x faster.

Also tested and rejected as default: fusing MLP `gate_proj + up_proj` (`12288 -> 24576` on 9B) regressed `quantized_matmul` + `swiglu` (`0.562 ms -> 0.710 ms` per layer at `S=1`, `27.8 ms -> 34.9 ms` at `S=512`), so MLP and Attention projections remain unfused by default (`fuse_attention_qkv=False`, `fuse_mlp_gate_up=False`).

## Correctness & Tests

- `test_kernels.py`: **299 passed**, `1.000000` bit-exact match with stock MLX in `bfloat16` across all 7 outputs (`18,432,000/18,432,000` on `q` and `k`, `27,660,288/27,660,288` on `v`), and strictly within `atol=1e-2` (bf16), `1e-3` (fp16), `1e-4` (fp32) against a pure FP32 reference.
- `test_qwen35_fast.py`: **34 passed**, covering 4-bit `QuantizedLinear` fusion, `bf16` / `fp16` / `4-bit` forward and `S=128` prefill + 64-step decode cache parity, `ArraysCache` left-padding masks and `lengths` fallback accounting, and `98.96%` (`95/96`) greedy decode parity on the real `mlx-community/Qwen3.5-0.8B-4bit` checkpoint.

```bash
.venv/bin/python -m pytest examples/qwen35_fast_1_9b -q
.venv/bin/python examples/qwen35_fast_1_9b/benchmark_e2e.py --rounds 5
```

## Files

- `kernels.py`: `fused_conv1d_silu_qknorm_step`, `fused_rmsnorm_silu_gate`, zero-copy `_split` variants, stock baselines, and FP32 references.
- `patcher.py`: `patch_qwen35_model`, `FusedGatedDeltaNet`, `fuse_linears`, `FALLBACK_STATS`.
- `task.py`: `KernelTask` (`get_task()`, `get_gate_task()`) for `mlx-kda verify` and `mlx-kda profile`.
- `benchmark_e2e.py`: end-to-end 4-bit parity and throughput benchmark (`benchmark.csv`, `docs/samples.json`).
- `upstream_mlx_lm.patch`: unified diff showing the zero-copy split kernel integration in `mlx_lm/models/qwen3_5.py`.
- `test_kernels.py`, `test_qwen35_fast.py`: unit and full-model parity test suites.
- `docs/plan.md`, `docs/draft.md`, `candidates.jsonl`: optimization plan, design notes, and candidate log.
