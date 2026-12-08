# DeepSeek-V4.1 mHC `sinkhorn` on Apple M4 Max

Optimized Metal implementation of [`mlx_lm/models/deepseek_v41/kernels.py`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/deepseek_v41/kernels.py) (`ml-explore/mlx-lm` commit `3c5fda5`, MLX `0.32.5`, December 2026).

In DeepSeek-V4.1's `HyperConnection` layer (default `hc_mult = 4`, `hc_sinkhorn_iters = 20`, `hc_eps = 1e-6`), every token runs `2 * iters - 1` alternating column and row normalizations over `HC x HC` doubly-stochastic mixing matrices. On an Apple M4 Max (32-core GPU, `applegpu_g16s`, 36 GB unified memory, 36 MB SLC), [`kernels.py`](kernels.py) beats stock `mlx-lm` across **all 38 measured workload/cache rows** by **1.17x to 31.18x** (`min`, up to **39.30x** median) while staying within **`2.98e-07`** max absolute error (`0.006` of `atol=1e-5, rtol=1e-4` tolerance) against the pure FP32 CPU oracle.

## Why Upstream `sinkhorn` Was Slow

1. **Runtime ternary indexing forces stack spilling (`~60-80%` of runtime cost):** Stock `upstream_kernels.py` declares `float m[HC * HC]` per thread and alternates columns and rows inside a single loop using `int k = rows ? a * HC + b : b * HC + a`. That runtime index stops the Metal compiler from keeping `m` in registers, turning a tiny matrix norm into stack reads and writes (256 floats at `HC = 16`, 1024 at `HC = 32`).
2. **Repeated IEEE FP32 divisions under MLX safe math:** `mx.fast.metal_kernel` compiles with `math_mode = "safe"` by default in MLX `0.32.5`. Upstream executes `HC * HC` IEEE divisions per half step (`624` divisions per matrix for `HC=4, ITERS=20`).
3. **Reshape graph overhead on small batches:** Upstream builds `comb.reshape(-1, hc, hc)` and `out.reshape(comb.shape)` on every invocation (~`0.3 us` at the `4 us` launch floor).

## How [`kernels.py`](kernels.py) Fixes It

* **Register-only `simd_shuffle_xor` sub-warp mapping (`16..64` floats/lane):** Layout sweeps showed a sharp spill cliff above `64` floats (`16 float4` registers) per lane on `applegpu_g16s`. `kernels.py` assigns `L = HC^2 / E` adjacent lanes of a 32-lane simdgroup so each lane keeps 4 to 16 `float4` values in registers (`HC=4`: 1 lane, `HC=8`: 2 lanes, `HC=16`: 4 lanes, `HC=32`: 16 lanes), with zero threadgroup memory and zero `threadgroup_barrier` calls.
* **Static unrolled passes + single `fast::divide` reciprocal:** Splitting column and row steps eliminates runtime index selection, and replacing `HC` divisions per sum with one `fast::divide(1.0f, s + e)` reciprocal plus `HC` multiplies keeps the rest of the kernel in safe math while matching the IEEE CPU oracle to `2.98e-07`.
* **Coalesced `packed_float4` IO + safe fallback:** Neighboring lanes access contiguous `float4` chunks, non-power-of-two or `HC > 32` matrices fall back to a static scalar-indexed register kernel, and CPU/empty/`iters < 1` inputs execute upstream's MLX array loop.

## M4 Max Benchmark Results (Warm & `>= 192 MB` Cold)

Measured on Apple M4 Max (32-core GPU, 36 GB unified memory, macOS `powermode 1` / Battery) using interleaved round-robin (`timing.time_many`) inside `mlx_kda.lock.gpu_benchmark_lock()`. Cold runs walk a contiguous ring buffer of distinct matrices (`>= 192 MiB`, exceeding the 36 MB SLC by `> 5x`; for tiny-`N` workloads like `HC4_N1` and `HC4_N32`, `bench.py` pads slots across a `>= 192 MiB` backing allocation so every dispatch still evicts SLC). Independent equal-iteration 2-way runs confirm **31.23x warm / 31.26x cold** on `HC4_N16384_IT20`, **14.65x warm / 11.87x cold** on `HC8_N16384_IT10`, and **17.44x warm / 15.25x cold** on `HC16_N16384_IT10` (and **30x to 85x** over `@mx.compile` pure MLX). Full 342-row sweep output across all 9 implementations is in [`benchmark.csv`](benchmark.csv).

| Workload | Mode | Baseline min / med (us) | `kernels.py` min / med (us) | Speedup (min / med) | Max Abs Err vs FP32 |
|---|---|---:|---:|---:|---:|
| `HC4_N1_IT20` (decode, shipping) | Warm | 4.84 / 5.18 | 4.01 / 4.06 | **1.21x** / 1.27x | 5.96e-08 |
| `HC4_N1_IT20` (decode, shipping) | Cold | 5.38 / 5.50 | 4.44 / 4.51 | **1.21x** / 1.22x | 5.96e-08 |
| `HC4_N32_IT20` (shipping) | Warm | 5.07 / 5.26 | 4.02 / 4.09 | **1.26x** / 1.29x | 1.19e-07 |
| `HC4_N32_IT20` (shipping) | Cold | 5.64 / 5.70 | 4.56 / 4.67 | **1.24x** / 1.22x | 1.19e-07 |
| `HC4_N1024_IT20` (shipping) | Warm | 11.36 / 12.59 | 4.05 / 4.19 | **2.80x** / 3.00x | 2.38e-07 |
| `HC4_N1024_IT20` (shipping) | Cold | 8.77 / 9.30 | 4.33 / 4.46 | **2.02x** / 2.08x | 2.38e-07 |
| `HC4_N16384_IT20` (prefill, shipping) | Warm | 139.12 / 199.10 | 4.47 / 6.11 | **31.13x** / 32.57x | 2.98e-07 |
| `HC4_N16384_IT20` (prefill, shipping) | Cold | 191.73 / 265.12 | 6.15 / 6.75 | **31.18x** / **39.30x** | 2.98e-07 |
| `HC4_N16384_IT5` | Warm | 27.85 / 44.89 | 4.32 / 4.40 | **6.45x** / 10.21x | 1.79e-07 |
| `HC4_N16384_IT5` | Cold | 73.45 / 75.92 | 5.71 / 5.74 | **12.87x** / 13.22x | 1.79e-07 |
| `HC8_N1024_IT10` | Warm | 13.89 / 16.02 | 4.24 / 4.38 | **3.27x** / 3.66x | 1.79e-07 |
| `HC8_N1024_IT10` | Cold | 13.37 / 18.84 | 4.56 / 4.71 | **2.93x** / 4.00x | 1.79e-07 |
| `HC8_N16384_IT10` | Warm | 280.45 / 296.47 | 19.89 / 20.75 | **14.10x** / 14.29x | 2.38e-07 |
| `HC8_N16384_IT10` | Cold | 272.39 / 302.20 | 23.38 / 25.58 | **11.65x** / 11.81x | 2.38e-07 |
| `HC16_N1024_IT10` | Warm | 48.00 / 86.09 | 4.82 / 7.02 | **9.96x** / 12.26x | 1.79e-07 |
| `HC16_N1024_IT10` | Cold | 130.03 / 192.77 | 8.52 / 10.47 | **15.26x** / 18.41x | 1.79e-07 |
| `HC16_N16384_IT10` | Warm | 2114.73 / 2289.77 | 127.00 / 133.87 | **16.65x** / 17.11x | 2.38e-07 |
| `HC16_N16384_IT10` | Cold | 2669.90 / 2867.93 | 157.49 / 193.91 | **16.95x** / 14.79x | 2.38e-07 |
| `HC4_N73_IT7` (holdout) | Warm | 5.13 / 5.20 | 4.15 / 4.22 | **1.24x** / 1.23x | 1.19e-07 |
| `HC4_N73_IT7` (holdout) | Cold | 5.58 / 5.64 | 4.59 / 4.66 | **1.22x** / 1.21x | 1.19e-07 |
| `HC6_N300_IT3` (holdout, odd HC) | Warm | 9.05 / 9.19 | 7.65 / 7.87 | **1.18x** / 1.17x | 1.19e-07 |
| `HC6_N300_IT3` (holdout, odd HC) | Cold | 6.13 / 6.85 | 5.07 / 5.74 | **1.21x** / 1.19x | 1.19e-07 |
| `HC32_N129_IT4` (holdout) | Warm | 39.78 / 51.97 | 5.41 / 6.23 | **7.36x** / 8.35x | 1.79e-07 |
| `HC32_N129_IT4` (holdout) | Cold | 36.82 / 88.28 | 6.82 / 12.72 | **5.40x** / 6.94x | 1.79e-07 |

## Candidate Progression (`candidates.jsonl`)

| Candidate | Strategy | Speedup Range (38 rows) | Outcome |
|---|---|---:|---|
| `c7_upstream_fastdiv` | `fast::divide` in upstream loop | 0.79x - 1.62x | Rejected (13/38 slower; stack indexing untouched) |
| `c1_recip_scalar` | `1.0f / (s + e)` + `float4` IO in upstream loop | 0.90x - 1.79x | Rejected (stack indexing untouched) |
| `c5_vec_thread` | 1 thread/matrix, static passes + `float4` | 0.63x - 27.18x | Rejected (spills above 64 floats; `0.63x` at `HC=32` cold) |
| `c2_row_per_lane` | `HC` lanes/matrix (`1` row/lane) + shuffles | 1.16x - 18.61x | Rejected (excess shuffles at `HC <= 16`) |
| `c3_elem_per_lane` | Up to 32 lanes/matrix (row + col shuffles) | 1.16x - 8.95x | Rejected (excess shuffles and repeated reciprocals) |
| `c6_adaptive_ieee` | Adaptive `16..64` floats/lane, IEEE reciprocal | 1.16x - 14.71x | Rejected as default (1.3x-2.1x slower than `c4` on large `N`) |
| `c4_adaptive` (**`kernels.py`**) | Adaptive `16..64` floats/lane + `fast::divide` | **1.17x - 31.18x** | **Winner** (0 regressions across all 38 rows) |

## Files and Reproduction

* [`baseline.py`](baseline.py) / [`upstream_kernels.py`](upstream_kernels.py): Verbatim `mlx-lm` kernel (`3c5fda5`) and pure CPU FP32 reference.
* [`kernels.py`](kernels.py): Winning kernel with non-Metal fallback and `dispatch_config`.
* [`task.py`](task.py): `KernelTask` definition (`get_task()`).
* [`upstream_mlx_lm.patch`](upstream_mlx_lm.patch): Unified diff against `mlx_lm/models/deepseek_v41/kernels.py`.
* [`docs/plan.md`](docs/plan.md), [`docs/draft.md`](docs/draft.md), [`candidates/NOTES_fable.md`](candidates/NOTES_fable.md).

```bash
.venv/bin/pytest examples/deepseek_v41_sinkhorn -v
.venv/bin/python examples/deepseek_v41_sinkhorn/bench.py --candidates --csv examples/deepseek_v41_sinkhorn/benchmark.csv
```
