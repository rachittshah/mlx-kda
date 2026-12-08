# Optimization Plan: DeepSeek-V4.1 `sinkhorn` on Apple M4 Max

Target upstream file: `mlx_lm/models/deepseek_v41/kernels.py` (`ml-explore/mlx-lm` main `3c5fda5`, MLX `0.32.5`).
Target architecture (December 2026): DeepSeek-V4.1 Manifold Hyper-Connections (`HyperConnection`, default `hc_mult = 4`, `hc_sinkhorn_iters = 20`, `hc_eps = 1e-6`, plus wider `HC = 8, 16, 32` mixing matrices).

## 1. Baseline Bottleneck Analysis

In stock `mlx-lm`, `_make_sinkhorn_kernel` assigns one thread per `HC x HC` matrix (`uint n = thread_position_in_grid.x;`):

1. **Stack-allocated matrix indexed by runtime branch:**
   Every thread declares `float m[HC * HC]` and runs `2 * ITERS - 1` iterations using `rows ? a * HC + b : b * HC + a`. Because the index depends on `rows`, the compiler cannot promote `m` into registers cleanly and spills at larger `HC` (`HC = 16` holds 256 floats per thread).
2. **Repeated IEEE divisions in safe math mode:**
   MLX `0.32.5` compiles `mx.fast.metal_kernel` with `math_mode = "safe"` by default. Upstream executes `m[k] = m[k] / d` inside the inner loop (`HC * HC` IEEE FP32 divisions per half step, e.g. `39 * 16 = 624` divisions per matrix for `HC = 4, ITERS = 20`, or `4,864` divisions per matrix for `HC = 16, ITERS = 10`).
3. **Uncoalesced loads and wrapper overhead:**
   Adjacent threads stride by `HC * HC * 4` bytes (64 B at `HC = 4`, 1024 B at `HC = 16`) instead of coalesced `float4` reads, and `comb.reshape(-1, hc, hc)` / `out.reshape(comb.shape)` adds two reshape graph nodes on every launch (~0.3 us at the ~4 us launch floor).

## 2. Ranked Candidate Hypotheses

| Rank | Hypothesis | Expected Mechanism | Risk / Watch-out |
|---:|---|---|---|
| **H1 (Primary)** | **Adaptive Simdgroup Layout (`16..64` floats/lane) + `simd_shuffle_xor` + `fast::divide` Reciprocal + Zero-Reshape Wrapper** | Split each `HC x HC` matrix across `L = HC*HC / E` adjacent lanes of a 32-lane simdgroup so each lane holds `16..64` floats in `float4` registers (`HC=4`: 1 thread, `HC=8`: 2 lanes, `HC=16`: 4 lanes, `HC=32`: 16 lanes). Static separate row/col passes, `simd_shuffle_xor` butterflies for cross-lane column sums (zero shared memory, zero barriers), one `fast::divide(1.0f, s + e)` reciprocal per sum, and flat buffer indexing without reshape nodes. | Verify `fast::divide` error stays far inside `atol=1e-5, rtol=1e-4` across 20+ iterations; guard out-of-bounds tail lanes so they still participate in `simd_shuffle_xor` safely; fall back for odd/non-power-of-two `HC`. |
| **H2** | **One Lane Per Row (`c2_row_per_lane`)** | Always assign `HC` lanes per matrix (`HC=4`: 8 matrices/simdgroup, `HC=32`: 1 matrix/simdgroup). | More shuffles and repeated reciprocals at `HC = 4, 8, 16` than needed. |
| **H3** | **One or Two Elements Per Lane (`c3_elem_per_lane`)** | Pack maximum lanes per matrix (`16` lanes at `HC=4`, `32` lanes at `HC=8, 16, 32`), shuffling both row and column sums. | Highest shuffle and reciprocal count; extra parallelism adds overhead when `N` is large and hits the launch floor when `N` is small. |
| **H4** | **Single-Thread Vectorized (`c5_vec_thread`) and Arithmetic-Only (`c1`, `c7`)** | Isolate static passes + `float4` (`c5`) and reciprocal/fastdiv arithmetic (`c1`, `c7`) without cross-lane cooperation. | `c5` will hit the ~64-float register cap at `HC = 16` and `HC = 32`; `c1`/`c7` keep the `rows ? :` array indexing bottleneck. |

## 3. Verification and Benchmark Protocol

- **Correctness:** Compare against a pure CPU FP32 oracle (`reference_sinkhorn`, IEEE division, exact upstream half-step order) across all 19 workloads (including holdouts `N = 73`, `ITERS = 1`, `ITERS = 7`, `HC = 6`, `HC = 32`), 325 sweep cases across simdgroup/threadgroup edges (`N = 1..4097`), offset +4-byte views, transposed/strided/broadcast views, `float16`/`bfloat16` inputs, and all 5 `mlx-kda verify` anti-sabotage gates.
- **Timing:** Interleaved round-robin (`timing.time_many`) inside `mlx_kda.lock.gpu_benchmark_lock()` in both **SLC-Warm** and **DRAM-Cold** (`>= 192 MB` ring of distinct matrices, capped at `MAX_RING_SETS = 16384`).
