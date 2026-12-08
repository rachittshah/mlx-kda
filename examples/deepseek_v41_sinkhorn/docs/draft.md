# Design Log and Architecture Notes: DeepSeek-V4.1 `sinkhorn`

## Root Causes in the Upstream Kernel

Profiling seven incremental candidates on the 32-core M4 Max isolated three distinct causes for upstream's cost:

1. **Runtime index selection forces stack spilling (`~60-80%` of compute-bound cost):**
   Upstream's inner loop branches on `rows ? a * HC + b : b * HC + a` inside `float m[HC * HC]`. Changing only the division (`c7_upstream_fastdiv` using `fast::divide(m[k], d)`) or replacing `HC` divisions with one `1.0f / (s + e)` (`c1_recip_scalar`) only yields `1.2x-1.9x` on `HC=4/8` and `~1.0x` on `HC=16`. Splitting the iteration into static unrolled column and row passes lets the Metal compiler keep every matrix element in `float4` registers, producing an immediate jump (up to `28x-39x` at `HC=4, N=16384`).
2. **Per-lane register sweet spot (`16..64` floats per lane):**
   Layout sweeps across `E in {1, 2, 4, 8, 16, 32, 64, 128, 256}` floats per lane show a clear cliff above `64` floats (`16 float4` registers) per thread on `applegpu_g16s`:
   - Single-thread-per-matrix (`c5_vec_thread`) ties `c4` at `HC = 4` (`16` floats) and `HC = 8` warm (`64` floats), falls behind `c4` at `HC = 8` cold, collapses to `1022 us` (same as upstream `1056 us`) at `HC = 16` (`256` floats), and loses to upstream (`0.68x` cold) at `HC = 32` (`1024` floats, ~1s first-call compile).
   - Splitting matrices over `L = 2, 4, 16` lanes (`HC = 8, 16, 32`) keeps every lane at `32..64` floats while using only `1..4` `simd_shuffle_xor` steps and zero threadgroup barriers.
   - Using too many lanes (`c2_row_per_lane` and `c3_elem_per_lane`) adds redundant shuffle butterflies and repeated reciprocals per matrix (`HC=4` at `N=16384`: `4.3 us` for 1 lane, `6.8 us` for 4 lanes, `13.6 us` for 16 lanes).
3. **Safe math default in MLX `0.32.5` + reshape overhead:**
   Because MLX compiles Metal kernels with `math_mode = "safe"`, `1.0f / x` compiles to a full IEEE division. Replacing only the reciprocal with `fast::divide(1.0f, s + e)` (keeping the rest of the shader in safe math) speeds up compute-bound shapes by `1.2x-1.6x` (`c4` vs `c6_adaptive_ieee`) with virtually identical accuracy (`3.0e-07` vs `2.4e-07` max abs error vs FP32 IEEE oracle, `< 0.01` of tolerance). Indexing the flat buffer directly without `comb.reshape(-1, hc, hc)` removes two graph reshape nodes (~`0.3 us` per launch floor).

## Winning Adaptive Mapping (`kernels.py`)

| `HC` | Matrix elems | Lanes / matrix (`L`) | Floats / lane (`E`) | Shuffles / col pass | Matrices / 32-lane simdgroup |
|---:|---:|---:|---:|---:|---:|
| `4` | 16 | 1 | 16 (4 `float4`) | 0 | 32 |
| `8` | 64 | 2 | 32 (4 rows) | 1 (`xor 1`) | 16 |
| `16` | 256 | 4 | 64 (4 rows) | 2 (`xor 1, 2`) | 8 |
| `32` | 1024 | 16 | 64 (2 rows) | 4 (`xor 1, 2, 4, 8`) | 2 |
| Other (`6`, `12`, `>32`, `<4`) | `HC^2` | 1 (scalar fallback) | `HC^2` | 0 | 32 |

## Edge Cases and Guardrails

- **Tail lanes and `simd_shuffle_xor`:** Grid size rounds up to a simdgroup multiple (`32`). Tail lanes past `N` compute `base = (lane & (lanes - 1)) * E` (reading matrix 0, guaranteed in bounds), take part in all `simd_shuffle_xor` butterflies, and skip output stores (`if (live)`).
- **Non-16-byte-aligned views and `constant` address space:** Vector loads use `packed_float4`, which only requires 4-byte alignment (verified at `+4 byte` offsets). In the scalar fallback, inputs with `< 8` elements (`HC < 4`) are routed to element-wise loads because MLX binds buffers `< 8` elements in `constant` address space where `device packed_float4*` does not compile.
- **Hardware portability and lazy probing:** On the first cooperative GPU call (`HC > 4`), a cached 1-thread probe checks `threads_per_simdgroup == 32` (never launching Metal work at module import) and routes non-32-lane GPUs to the static scalar fallback. CPU, `iters < 1`, and empty tensors use the exact upstream array loop.
- **Reciprocal dynamic range:** `fast::divide(1.0f, s + e)` matches IEEE `m / (s + e)` to `<= 2.98e-07` across all probability matrices (`comb = softmax(logits) + 1e-6`, including near-zero `1e-12` and all-zero rows). Only extreme unnormalized inputs with row/column sums exceeding `~8.5e37` (where `1 / s < FLT_MIN` is subnormal) flush the reciprocal to zero; Sinkhorn probability inputs stay inside `[1e-6, HC]`.
