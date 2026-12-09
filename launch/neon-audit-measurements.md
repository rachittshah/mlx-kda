# Neon audit measurements

Some numbers in the README, the figures and the launch posts are not rows in an `examples/*/benchmark.csv`. They come from the independent Gemini 4 Neon audits that had to pass before each branch merged. This page records them in one place so every number in `launch/` and `assets/` has a source inside the repo.

All runs: Apple M4 Max (32-core GPU, 36 GB, `applegpu_g16s`), MLX 0.32.5, mlx-lm 0.32.2, battery power in low power mode, December 8, 2026, inside `gpu_benchmark_lock()`. Warm reuses the same inputs. Cold rotates through distinct buffers of at least 192 MiB unless a row says otherwise. Times are microseconds per call (min over rounds).

## Native probe and SLC mirage (audit of `6016c39`, fixes in `0a6c108`)

`mlx-kda hardware --overhead`, 100 iterations:

| Measure | Median |
|---|---:|
| Empty dispatch, `MTLCommandBuffer` GPU timestamps | 2.50 us |
| Empty dispatch, `MTLCounterSampleBuffer` timestamps (1 ns period) | 2.54 us |
| CPU round trip | 122.56 us |

The empty-dispatch figure moves with GPU clocks. Two reruns while writing this page printed 2.50 us (median of 200) and 6.25 us, so read it as a floor, and measure your own machine with the same command.

Sum kernel, same input every call (warm) against a rotating ring (cold):

| Input | Warm | Warm GB/s | Cold | Cold GB/s | Cold ring | Warm overstates by |
|---:|---:|---:|---:|---:|---:|---:|
| 8 MiB | 30.70 us | 273.3 | 65.07 us | 128.9 | 168 MiB | 2.12x |
| 16 MiB | 53.86 us | 311.5 | 86.24 us | 194.5 | 176 MiB | 1.60x |
| 24 MiB | 85.24 us | 295.2 | 116.22 us | 216.5 | 192 MiB | 1.36x |

## Vector-gated DeltaNet (audit of `cc5923c`, fixes in `9963f8c`)

Equal-`k` interleaved runs against `mlx_lm.models.gated_delta.gated_delta_kernel` called directly:

| Workload | Warm stock -> new | Warm | Cold stock -> new | Cold |
|---|---:|---:|---:|---:|
| `decode_b1_t1` | 14.24 -> 9.74 | 1.46x | 14.41 -> 13.68 | 1.05x |
| `decode_b4_t1` | 42.92 -> 41.99 | 1.02x | 53.44 -> 53.49 | 1.00x |
| `prefill_t64` | 134.78 -> 57.91 | 2.33x | 117.26 -> 60.59 | 1.94x |
| `prefill_t256` | 517.11 -> 178.23 | 2.90x | 383.92 -> 184.84 | 2.08x |
| `holdout_dk64_t37_masked` | 24.56 -> 7.76 | 3.17x | 23.42 -> 8.88 | 2.64x |
| `holdout_dv100_odd` | 7.46 -> 6.42 | 1.16x | 9.17 -> 8.33 | 1.10x |
| `holdout_dk256_gqa8` | 28.03 -> 16.54 | 1.69x | 26.90 -> 17.36 | 1.55x |

These are lower than the sweep in `examples/gated_delta_kda/benchmark.csv` on most rows (3.05x / 2.14x on `prefill_t256`). The README and the launch posts quote this lower set. The sweep has `holdout_dv100_odd` at 0.97x cold, and the PR description reports that row.

Numerics against a NumPy FP64 oracle, `T=256`, bf16: output error 2.40e-4 and final-state error 1.04e-7 (stock: 2.40e-4 and 1.41e-7). Before the fix, a `float32` `beta` was cast to bf16 and the `T=64` final-state error was 1.59e-3 against 1.31e-7 for stock.

## Kimi-K3 and DeepSeek-V4.1 (audit of `963b970`, fixes in `9cf467b`)

Equal-iteration 2-way runs against the verbatim `mlx-lm` kernels, alternating round order:

| Kernel | Workload | Warm stock -> new | Warm | Cold stock -> new | Cold |
|---|---|---:|---:|---:|---:|
| sinkhorn | `HC4_N16384_IT20` | 208.47 -> 6.68 | 31.23x | 214.19 -> 6.85 | 31.26x |
| sinkhorn | `HC8_N16384_IT10` | 247.07 -> 16.86 | 14.65x | 273.94 -> 23.07 | 11.87x |
| sinkhorn | `HC16_N16384_IT10` | 1527.61 -> 87.60 | 17.44x | 1641.51 -> 107.65 | 15.25x |
| attn_res | `K16_N128_D7168` bf16 | 115.35 -> 72.45 | 1.59x | 250.21 -> 166.02 | 1.51x |
| attn_res | `K16_N512_D7168` bf16 | 1385.38 -> 1087.38 | 1.27x | 1362.38 -> 1110.86 | 1.23x |
| attn_res | `K16_N512_D7168` fp16 | 1359.08 -> 1151.17 | 1.18x | 1297.58 -> 1136.46 | 1.14x |

The example READMEs record the speedups in this table. The Kimi-K3 bugs fixed in `9cf467b`: reading a bf16 `w_eff` through `float4*` gave an error of 3.02 (3.16 for fp16) and read twice the buffer's size, and mixed `raw` / `partial_sum` dtypes returned NaN. With the guard, mixed-dtype error matches upstream (8.23e-4 to 4.12e-3).

## Qwen3.5 (audit of `2885617`, fixes in `b1cce62`)

The isolated kernel and end-to-end tables in `examples/qwen35_fast_1_9b/README.md` and `benchmark.csv` are the audited numbers. Before the fix, fusing the four GDN input projections changed MLX's tiled `qmm` schedule at prefill: up to 5.59 logit error and 5.35 KV cache drift on 4B, and greedy match of 46.1% (0.8B), 14.8% (2B) and 11.7% (9B).

## Bugs found per branch

| Branch | Audit fix commit | What the audit found |
|---|---|---|
| `feat/profiler-core` | `0a6c108` | Gate 4 passed NaN where the reference was `-inf` |
| `feat/skills-wiki` | `d9db26c` | A canary example that failed in a warm allocator, installer argument bugs, CLI doc drift |
| `feat/track-gdn` | `9963f8c` | `float32` `beta` cast to bf16, `T=0` Metal compile crash in the upstream patch |
| `feat/track-kimi-ds` | `9cf467b` | bf16 `w_eff` read as `float4`, Metal launch at import time, cold rings inside the SLC, unequal iteration counts |
| `feat/fast-1-9b` | `b1cce62` | 4-bit `qmm` prefill drift hidden by the tests, Gate 4 NaN, training path without a VJP |
