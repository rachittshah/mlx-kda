# Design Log and Architecture Notes: Kimi-K3 `attn_res_combine`

## Bottleneck Diagnosis on M4 Max

Apple's stock `attn_res_combine` kernel (`_ATTN_RES_SOURCE` in `mlx_lm/models/kimi_k3/kernels.py`) has two distinct regimes on the 32-core Apple M4 Max:

1. **Prefill (`N = 128..512`):** For `K = 8, D = 4096` (`bfloat16`), `raw` is `33.6 MB` at `N=512`. For `K = 16, D = 7168`, `raw` is `29.4 MB` at `N=128` and `117.4 MB` at `N=512`. Because the stock kernel reads `raw` once to dot with `w_eff` and reads `raw` a second time after softmax to accumulate the weighted output, `K=16, N=512` streams `~235 MB` of `raw` instead of `117.4 MB`, spilling past the 36 MB SLC between passes.
2. **Decode (`N = 1..16`):** Each token runs one threadgroup (`grid = (512, N, 1)`), leaving 31 of 32 GPU cores idle at `N = 1`. At the same time, actual GPU time for reading `64..224 KB` at `N = 1` is under `2 us`, while eager Python primitive setup of `mx.fast.metal_kernel` costs `~6.0-6.3 us`.

## What Worked and What Failed

1. **Typed vector loads vs pointer bit-casting (costly early pitfall):**
   Reinterpreting `bfloat*` as `ushort*` / `uint4*` and shifting bits `(uint(bits) << 16)` in Metal measured **4x to 5x slower** than upstream on `K16` prefill (`648 us` vs `133 us` on `K16_N128`) because Metal failed to coalesce the bit-shifted scalar loads as typed `bfloat4` loads. Switching to typed `Pair8<T>` (`vec<T, 4> a; vec<T, 4> b;`) and `float4(vec<bfloat, 4>)` conversions recovered full vector load throughput (`138 us` vs `167 us`).
2. **Why `c3_splitd` lost on decode (~0.50x):**
   Splitting `D` into 64-vector chunks across `8..14` threadgroups (`partials` + `finish`) successfully lit up more GPU cores, but launching two sequential Metal kernels doubled the `~6 us` dispatch floor to `12-20 us`, while total data per decode token (`64..224 KB`) is far too small to pay back a second dispatch.
3. **Why `c1_vec_twopass` was rejected (~0.76x-1.18x):**
   Vectorizing loads without caching `raw` in registers still reads `raw` twice from DRAM and adds live `float w[8], p[8], r[8], o[8]` vectors at `T = 512`, raising register pressure at `K = 16` without halving memory traffic.
4. **Why raising the register cache cap from 128 B (`c2`/`c4`) to 256 B (`c6` / `kernels.py`) mattered for `K = 16`:**
   With `T = 896` (`M = 1, V = 8`) for `D = 7168` (`bfloat16` / `float16`), a 128 B/thread cap leaves `K = 16` (`16 * 16 B = 256 B`, or `64` 32-bit registers per thread) on the two-pass path (`CACHE = false`), so `K16_N512` regressed or stalled (`0.77x-0.96x` on controlled sweeps). Raising `_BUDGET_BYTES = 256` keeps `K = 16, D = 7168` inside registers without hitting the spill cliff, turning `K16_N128` and `K16_N512` into consistent `1.2x-1.6x` min (`1.8x-2.2x` median) wins by reading `raw` once.
5. **K-loop unrolling vs rolling:**
   Keeping `#pragma clang loop unroll(full)` on `K` beat un-unrolled `K` (`17.3 us` vs `22.4 us` on `K8_N128`, `626 us` vs `744 us` warm on `K16_N512_bfloat16`) because full unrolling lets the Metal compiler issue all `K` vector loads ahead of dependent FMAs.
6. **Host-side `mx.compile` for decode (`N <= 16`):**
   Tracing the Metal kernel call in `mx.compile` removes ~1.5-2.0 us of Python dispatch setup at decode (`N = 1, 4, 9`), dropping `K8_N1` from `~6.2 us` to `~4.6-4.8 us` (`1.27x-1.35x`). Prefill (`N > 16`) remains eager so varying prompt lengths never trigger graph retracing.

## Edge Cases and Guardrails

- **Unaligned row-contiguous views:** `vec_ok<DT, V>` checks the low address bits of `raw`, `partial`, `w_eff`, and `out` at runtime and falls back to scalar `V = 1` within the same kernel when any view starts at an odd element offset (`flat[1:]`).
- **Non-divisible `D` and large `K`:** `vec_width(D, itemsize)` picks the largest power of two `<= 16 / itemsize` dividing `D` (`V = 4` for `D = 4100`, `V = 2` for `D = 2050` `float32`, `V = 1` for odd `D`). When `K * M * V * itemsize > 256`, `CACHE = false` safely reads `raw` in two passes.
- **64-bit offsets and exact max-logit softmax:** Row offsets use `ulong` to avoid 32-bit overflow at large `N * K * D`, and `tg_softmax` initializes `m = wt[K]` instead of `-1e30f` so extreme scaled inputs never mis-shift `exp`.
