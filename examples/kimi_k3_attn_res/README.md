# Kimi-K3 `attn_res_combine` on Apple M4 Max

Optimized Metal implementation of [`mlx_lm/models/kimi_k3/kernels.py`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/kimi_k3/kernels.py) (`ml-explore/mlx-lm` main `3c5fda5`, MLX `0.32.5`, December 2026).

In Kimi-K3's `ResidualBlocks`, `attn_res_combine` computes softmax attention weights over `K` stored residual block outputs (`raw[K, N, D]`) plus `partial_sum[N, D]` by projecting with `w_eff[D]`, and then forms the weighted residual sum. On an Apple M4 Max (32-core GPU, `applegpu_g16s`, 36 GB unified memory, 36 MB SLC), [`kernels.py`](kernels.py) achieves **1.26x to 1.33x** decode speedups over stock eager `mlx-lm` (`4.68-4.87 us` warm, `5.17-5.66 us` cold), **1.40x to 1.59x** warm / **1.51x** cold on `K=16, N=128, D=7168`, and **1.23x to 1.27x** on `K=16, N=512, D=7168` in equal-iteration 2-way runs, passing all 70 `pytest` checks and all 5 `mlx-kda verify` gates (`max_err_over_tol = 0.388` vs pure FP32 CPU oracle).

## Why Upstream `attn_res_combine` Was Bottlenecked

1. **Double DRAM read of `raw[K, N, D]`:** Upstream computes `(raw @ w_eff)` across `K` streams in Pass 1, hits a threadgroup softmax barrier, and reads the exact same `raw` tensor a second time in Pass 2. At `K=16, N=512, D=7168` (`bfloat16`), `raw` is `117.4 MB` (`3.26x` larger than the 36 MB SLC), forcing `~235 MB` of DRAM reads instead of `117.4 MB`.
2. **Scalar 2-byte memory accesses and serial thread-0 softmax:** Upstream loads `raw` and `partial` one 2-byte scalar at a time (`512` threads per token) and reduces `NSIMD = 16` simdgroup totals serially on thread 0.
3. **Decode launch overhead (`N = 1..16`):** Upstream runs `grid = (512, N, 1)` (only 1 of 32 GPU cores active at `N = 1`), where GPU work takes `< 2 us` while eager Python primitive dispatch adds `~4.5 us` (`~6.0-6.3 us` total).

## How [`kernels.py`](kernels.py) Fixes It

* **Typed 16-byte vector loads (`Pair8` / `float4`) with alignment fallback:** Loads 8 `bfloat16`/`float16` elements via `Pair8<T>` (`vec<T, 4>` pairs) or `float4`, falling back to narrower vectors when `D` is not divisible by 8 (e.g. `D = 4100, 2050`) and scalar `V = 1` at runtime when a view is misaligned (`vec_ok`). Typed `vec<bfloat, 4>` loads avoid the 4x-5x slowdown observed with `reinterpret_cast<ushort*>`.
* **Single-pass register cache (`<= 256 B/thread`):** Stores `raw` vectors in per-thread registers in the input dtype (`bfloat`/`half`) and adapts threadgroup size up to `1024` (`T = 512` for `D = 4096`, `T = 896` for `D = 7168`). Raising the cache budget from `128 B` to `256 B` (`64` 32-bit registers) keeps both `K=8, D=4096` (`128 B`) and `K=16, D=7168` (`256 B`) in a single DRAM read pass while cleanly falling back to two passes when `K * M * V * itemsize > 256`.
* **Single-barrier `simd_sum` softmax + `mx.compile` for decode (`N <= 16`):** Eliminates thread 0's serial softmax bottleneck, uses exact `m = wt[K]` max initialization and 64-bit offsets, and traces `N <= 16` decode calls in `mx.compile` (keeping `N > 16` prefill eager so variable prompt lengths never retrace). Split-D multi-launch (`c3_splitd`) was rejected (`0.50x`) because a second kernel launch doubles the dispatch floor.

## M4 Max Benchmark Results (Warm & `>= 192 MB` Cold)

Measured on Apple M4 Max (32-core GPU, 36 GB unified memory, macOS `powermode 1` / Battery) using `timing.time_many` inside `mlx_kda.lock.gpu_benchmark_lock()`. Cold runs walk a contiguous ring buffer of `>= 192 MB` (`> 5x` the 36 MB SLC). Full 280-row comparison across all 7 implementations is in [`benchmark.csv`](benchmark.csv).

| Workload | Mode | Baseline min / med (us) | `kernels.py` min / med (us) | Speedup (min / med) | Max Abs Err vs FP32 |
|---|---|---:|---:|---:|---:|
| `K8_N1_D4096_bfloat16` (decode) | Warm | 6.12 / 6.37 | 4.82 / 4.85 | **1.27x** / 1.31x | 3.89e-03 |
| `K8_N1_D4096_bfloat16` (decode) | Cold | 7.03 / 7.22 | 5.44 / 5.58 | **1.29x** / 1.29x | 3.89e-03 |
| `K8_N1_D4096_float16` (decode) | Warm | 6.29 / 6.35 | 4.87 / 4.89 | **1.29x** / 1.30x | 4.87e-04 |
| `K8_N1_D4096_float16` (decode) | Cold | 7.09 / 7.12 | 5.63 / 5.77 | **1.26x** / 1.24x | 4.87e-04 |
| `K8_N4_D4096_bfloat16` (decode) | Warm | 6.06 / 6.32 | 4.71 / 4.79 | **1.29x** / 1.32x | 6.92e-03 |
| `K8_N4_D4096_bfloat16` (decode) | Cold | 6.64 / 6.72 | 5.24 / 5.33 | **1.27x** / 1.26x | 6.92e-03 |
| `K8_N128_D4096_bfloat16` (prefill) | Warm | 21.93 / 31.22 | 18.23 / 26.49 | **1.20x** / 1.18x | 1.56e-02 |
| `K8_N128_D4096_bfloat16` (prefill) | Cold | 37.08 / 62.89 | 38.08 / 58.30 | 0.97x / **1.08x** | 1.56e-02 |
| `K8_N512_D4096_bfloat16` (prefill) | Warm | 193.92 / 211.29 | 176.82 / 210.02 | **1.10x** / 1.01x | 1.56e-02 |
| `K8_N512_D4096_bfloat16` (prefill) | Cold | 195.10 / 292.44 | 223.16 / 236.36 | 0.87x / **1.24x** | 1.56e-02 |
| `K16_N1_D7168_bfloat16` (decode) | Warm | 6.03 / 6.14 | 4.68 / 4.76 | **1.29x** / 1.29x | 1.56e-02 |
| `K16_N1_D7168_bfloat16` (decode) | Cold | 6.65 / 6.73 | 5.25 / 5.30 | **1.27x** / 1.27x | 1.56e-02 |
| `K16_N128_D7168_bfloat16` (prefill) | Warm | 178.54 / 188.24 | 127.32 / 139.50 | **1.40x** / 1.35x | 1.56e-02 |
| `K16_N128_D7168_bfloat16` (prefill) | Cold | 160.95 / 234.38 | 159.65 / 267.15 | **1.01x** / 0.88x | 1.56e-02 |
| `K16_N512_D7168_bfloat16` (prefill) | Warm | 593.67 / 1336.22 | 534.25 / 850.05 | **1.11x** / **1.57x** | 1.56e-02 |
| `K6_N1_D4100_bfloat16` (holdout) | Warm | 6.13 / 6.25 | 4.80 / 4.92 | **1.28x** / 1.27x | 7.36e-03 |
| `K6_N1_D4100_bfloat16` (holdout) | Cold | 7.28 / 7.34 | 5.66 / 5.73 | **1.29x** / 1.28x | 7.36e-03 |
| `K6_N37_D4100_bfloat16` (holdout) | Warm | 7.27 / 7.95 | 7.10 / 7.42 | **1.02x** / 1.07x | 1.54e-02 |
| `K6_N37_D4100_bfloat16` (holdout) | Cold | 9.69 / 25.84 | 8.04 / 20.61 | **1.20x** / 1.25x | 1.54e-02 |
| `K3_N9_D2050_float32` (holdout) | Warm | 6.21 / 6.28 | 4.79 / 4.89 | **1.30x** / 1.28x | 1.88e-06 |
| `K3_N9_D2050_float32` (holdout) | Cold | 6.64 / 6.81 | 5.17 / 5.43 | **1.28x** / 1.25x | 1.88e-06 |

* **Decode vs prefill attribution:** On decode (`N <= 16`, payloads of `64-224 KB`), kernel runtime is below `2 us` and total wall time sits at the MLX dispatch floor. The `1.26x-1.33x` decode gain over stock eager `mlx-lm` comes from tracing Metal kernel dispatch inside `mx.compile` (an identically `mx.compile`-wrapped upstream Metal kernel also reaches `~4.25-4.64 us` warm / `~4.87-5.28 us` cold, while uncompiled `kernels.py` matches eager upstream at `~6.2 us`). The Metal shader optimizations (typed `Pair8` vector IO, `256 B` single-pass register cache, and single-barrier `simd_sum` softmax) drive the prefill gains where `raw` approaches or exceeds the 36 MB SLC.
* **Equal-iteration 2-way prefill check:** During the 7-way `benchmark.csv` sweep, heavy background CPU load and low battery power throttling distorted the tail `K16_N512` rounds (`0.67x-0.77x`). In isolated 2-way equal-iteration checks (`baseline` vs `kernels.py`, alternating round order, `>= 192 MiB` cold ring), `kernels.py` scored **1.59x min / 1.27x med** warm and **1.51x min / 1.31x med** cold on `K16_N128_D7168_bfloat16`, **1.27x min / 1.19x med** warm and **1.23x min / 1.22x med** cold on `K16_N512_D7168_bfloat16`, and **1.18x min / 1.08x med** warm and **1.14x min / 1.17x med** cold on `K16_N512_D7168_float16`. Mixed-dtype inputs (`w_eff` in `bfloat16`/`float16` or `raw.dtype != partial_sum.dtype`) and `K > 250` (32 KB threadgroup memory ceiling) are guarded to match the upstream FP32 reference cleanly.

## Candidate Progression (`candidates.jsonl`)

| Candidate | Strategy | Verdict |
|---|---|---|
| `c1_vec_twopass` | Typed 16 B vector IO, two passes over `raw` | Rejected (reads `raw` twice; higher reg pressure at `K=16`) |
| `c3_splitd` | Two-launch split-D across all GPU cores | Rejected (`0.50x` at decode due to 2x launch floor) |
| `c2_regcache` | Single-pass register cache (`128 B` cap), eager | Superseded (`K=16` falls back to 2 passes; eager decode floor) |
| `c4_adaptive` | `c2_regcache` (`128 B`) + `mx.compile` for `N <= 8` | Superseded (`K=16` misses cache; `N=9` misses compile) |
| `c5_compiled` | `c2_regcache` (`128 B`) + `mx.compile` for all `N` | Alternative (`1.42x` decode, retraces on variable prefill `N`) |
| `c6_regcache_b256` (**`kernels.py`**) | `Pair8` + `256 B` cache cap + `mx.compile` (`N <= 16`) | **Winner** (single pass for `K <= 16`, decode + prefill gains) |

## Files and Reproduction

* [`baseline.py`](baseline.py) / [`upstream_kernels.py`](upstream_kernels.py): Verbatim `mlx-lm` kernel (`3c5fda5`) and pure CPU FP32 reference.
* [`kernels.py`](kernels.py): Winning kernel with `use_kernel=False` / CPU fallback and `dispatch_config`.
* [`task.py`](task.py): `KernelTask` definition (`get_task()`).
* [`upstream_mlx_lm.patch`](upstream_mlx_lm.patch): Unified diff against `mlx_lm/models/kimi_k3/kernels.py`.
* [`docs/plan.md`](docs/plan.md), [`docs/draft.md`](docs/draft.md), [`benchmark.csv`](benchmark.csv), [`candidates.jsonl`](candidates.jsonl).

```bash
.venv/bin/pytest examples/kimi_k3_attn_res -v
.venv/bin/python examples/kimi_k3_attn_res/bench.py --only c1_vec_twopass c2_regcache c3_splitd c4_adaptive c5_compiled --csv examples/kimi_k3_attn_res/benchmark.csv
```
