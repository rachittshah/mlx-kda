# Optimization Plan: Kimi-K3 `attn_res_combine` on Apple M4 Max

Target upstream file: `mlx_lm/models/kimi_k3/kernels.py` (`ml-explore/mlx-lm` main `3c5fda5`, MLX `0.32.5`).
Target architecture (December 2026): Kimi-K3 Attention Residual depth-mixing (`ResidualBlocks`, `K=6..16` residual blocks, `D=4096` or `7168`, `bfloat16` / `float16`).

## 1. Baseline Bottleneck Analysis

In stock `mlx-lm`, `_ATTN_RES_SOURCE` launches `grid = (512, N, 1)`, `threadgroup = (512, 1, 1)` where each threadgroup computes one token `n`:

1. **Double DRAM read of `raw[K, N, D]`:**
   - Pass 1 (lines 26-34) reads `raw[(k * N + n) * D + d]` across all `K` depth streams to compute dot products with `w_eff[d]`, plus `partial[d]`.
   - Pass 2 (lines 76-82) reads the exact same `raw[(k * N + n) * D + d]` and `partial[d]` tensors from memory a second time to form the softmax-weighted sum.
   - At `K=16, N=512, D=7168` (`bfloat16`), `raw` alone is `117.4 MB`, which is `3.26x` larger than the 36 MB M4 Max SLC. Pass 2 misses SLC and re-streams `117.4 MB` from DRAM (`~235 MB` total reads vs `132 MB` compulsory traffic).
2. **Scalar 2-byte memory accesses and serial thread-0 softmax:**
   - Upstream reads and writes 2-byte elements (`static_cast<float>(raw[...])`) one element per stride.
   - Thread 0 serially reduces `NSIMD = 16` simdgroup partials for `K + 2` accumulators and runs `exp` / `div` alone across two `threadgroup_barrier` calls.
3. **Under-occupied decode launch (`N = 1..8`) and host primitive overhead:**
   - At `N = 1`, upstream launches 1 threadgroup on 1 of 32 GPU cores (3.1% core occupancy), and eager Python invocation of `mx.fast.metal_kernel` spends ~6.0-6.3 us mostly on host dispatch before the GPU finishes ~2 us of work.

## 2. Ranked Candidate Hypotheses

| Rank | Hypothesis | Expected Mechanism | Risk / Watch-out |
|---:|---|---|---|
| **H1 (Primary)** | **Typed 16-Byte Vector IO + Register-Cached Single Pass (`<= 256 B/thread`) + Decode `mx.compile`** | Use typed `Pair8` (`vec<E,4>` pairs) / `float4` loads, adapt threadgroup `T <= 1024` so `M = ceil(D / V / T)` stays small, cache `raw` and `partial` in registers when `K * M * V * sizeof(T) <= 256 B`, use single-barrier `simd_sum` softmax across all threads, and trace `N <= 16` in `mx.compile`. | Register spill if cache budget exceeds 256 B/thread; raw-cast on unaligned row pointers (`offset1` views) requires runtime alignment check. |
| **H2** | **128 B Register Cache Cap (`K <= 8` only)** | Same single-pass kernel capped at 128 B/thread so `K=16, D=7168` (256 B/thread) falls back to two-pass reads. | Leaves `K=16` prefill reading `235 MB` twice from DRAM; test A/B against 256 B cap. |
| **H3** | **Split-D Multi-Threadgroup Decode (`c3_splitd`)** | Split `D` into chunks of 64 vectors so `N = 1` fans out across all 32 GPU cores (`partials` + `finish` launches). | Two Metal kernel launches double the ~6 us dispatch floor, likely losing at decode unless GPU work exceeds dispatch cost. |
| **H4** | **Two-Pass Vectorized (`c1_vec_twopass`)** | Vectorize upstream loads/stores without caching `raw` or changing threadgroup size. | Isolates vector IO gain without cutting DRAM traffic; may add register pressure at `K=16` with no traffic drop. |

## 3. Verification and Benchmark Protocol

- **Correctness:** Compare against a pure FP32 CPU reference (`reference_attn_res_combine` in `baseline.py`) and stock `baseline_attn_res_combine` across unseen seeds (`0, 42, 777`), `bfloat16`/`float16`/`float32`, non-divisible `D` (`4100`, `2050`, `2051`, `13`, `1`), `K=1..32`, strided/transposed/offset-1 views, peaked softmax with zero partial, CPU fallback, and all 5 `mlx-kda verify` anti-sabotage gates (`accuracy`, `strided`, `canary`, `special_values`, `determinism`).
- **Tolerances:** `bfloat16` (`atol=1e-2, rtol=1e-2`), `float16` (`atol=1e-3, rtol=1e-3`), `float32` (`atol=1e-4, rtol=1e-4`), `KernelTask` default `(1e-2, 1e-2)`.
- **Timing:** Interleaved round-robin (`timing.time_many`) inside `mlx_kda.lock.gpu_benchmark_lock()` in both **SLC-Warm** (1 reused input set) and **DRAM-Cold** (`>= 192 MB` distinct contiguous ring views defeating the 36 MB M4 Max SLC).
