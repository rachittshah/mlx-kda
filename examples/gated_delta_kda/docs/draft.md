# Engineering Notes: Vector-Gated DeltaNet Kernel Design

## Why Extending Upstream's Packed Layout Fails on Vector Gates

Upstream `mlx_lm/models/gated_delta.py` ships a packed kernel for scalar gates (`_make_gated_delta_packed_kernel`) with `lanes_per_row = 4` and `rows_per_simdgroup = 8` (`LPR=4, RPL=1`, 32 key columns per lane, 1 value row per lane). That works when `g` is a scalar float shared across all `Dk=128` columns, because each lane only needs `1` gate float plus `32` `k` and `32` `q` elements.

With a vector gate `g: [B, T, Hv, Dk]`, `LPR=4, RPL=1` forces every lane to load `32` floats of `g` alongside `32` `k` and `32` `q` elements for a single output row. When we tested `LPR=4, RPL=1` on vector gates, it ran slower than stock across the board (`0.78x` on `decode_b1_t1`, `0.86x` on `prefill_t256`).

Flipping the tile aspect ratio fixes this:

- Set `LPR = 16, RPL = 4` for `Dk = 128` (`VPL = 8` key columns and `4` consecutive value rows per lane, keeping the exact same `32` state floats per lane).
- Each SIMD-group covers `(32 / 16) * 4 = 8` value rows (`16` SIMD-groups per head for `Dv = 128`, down from `128`).
- Every lane loads `8` `q`, `8` `k`, and `8` `g` elements once per step and reuses them across `4` rows in registers (`4x` intra-lane reuse, `8x` total load reduction per head).
- Cross-lane reductions shrink from two 5-stage `simd_sum` calls per row to two 4-stage `simd_shuffle_xor` trees (`1, 2, 4, 8`) packed into `float4` vectors covering all `4` rows at once.

## Sweeping Register Pressure, Threadgroup Staging, and Algebra

Two independent candidate architectures were tested against stock `mlx-lm`:

1. **Register-tiled kernel (`kernels.py`, winner):** Swept `LPR in {4, 8, 16, 32}` and `RPL in {1, 2, 4, 8, 12, 16, 20, 24, 32}` on M4 Max.
   - `32` state floats per lane (`LPR=16, RPL=4` at `Dk=128`; `LPR=8, RPL=4` at `Dk=64`; `LPR=32, RPL=4` at `Dk=256`) hit the peak across prefill and decode.
   - `64` floats per lane slowed prefill (`1.13x` vs `1.57x` at `32` floats in the grid sweep) and slowed `decode_b4_t1`.
   - **`80+` floats per lane hit a sharp spill cliff:** `LPR=32, RPL=20` (80 floats) dropped to `0.58x`, and `96-128` floats (`LPR=4, RPL=4`, `LPR=8, RPL=8`, `LPR=32, RPL=32`) collapsed to `0.36x-0.40x` of stock.
2. **Threadgroup-staged double-buffered kernel (`NSG=4, TC=4, NBUF=2`, rejected in favor of pure register tiling):** Staged `TC=4` steps of `q, k, g, v, beta` into 32 KB threadgroup SRAM with double buffering (`NBUF=2`) and a direct `T<=4` decode path. It beat stock cleanly (`2.28x-2.59x` warm prefill, `1.78x-1.97x` cold prefill, `1.33x` warm `decode_b1_t1`), but lagged behind pure register tiling (`2.50x-3.05x` warm prefill, `2.06x-2.15x` cold prefill) because the two `threadgroup_barrier` synchronizations per 4-step chunk and threadgroup `y` staging cost more than reading `q, k, g` through L1/L2 with `RPL=4`.
3. **One-pass dual-dot algebra and split accumulators (both rejected):** Computing `S'.k`, `S'.q`, and `k.q` in a single loop with `y = S'.q + delta * (k.q)` was ~10% slower than the two-step order (`S'.k` then `S += delta*k`, `S.q`) because carrying extra `pk` and `pq` accumulators across all `RPL` rows increased register live range inside the serial loop. Splitting dot products into multiple `float4` accumulators also regressed ~7% for the same reason, whereas a single scalar `fma` chain per lane beat `float4` accumulators.
4. **Native Metal `bfloat4` and Python dispatch caching:** Reading and writing `bfloat16` through Metal's native `bfloat4(*reinterpret_cast<const device packed_bfloat4*>(p))` beat manual `ushort4 << 16` unpacking by ~8% and stays bit-identical to `static_cast<bfloat>(float)`. Pre-resolving `(kernel, template, grid, threadgroup, out_dtypes)` in an `@lru_cache` keyed on shape and dtype avoids ~5-8 us of per-call Python dataclass setup on `T=1` decode.

## Edge Cases and Guardrails

- **Tiny `v` buffers in Metal's `constant` address space:** MLX binds array inputs with `< 8` elements into the `constant` address space rather than `device`. A `const device packed_bfloat4*` cast on a `constant` pointer fails Metal validation. When `v.size < 8` (or `pad` is true or `RPL % 4 != 0`), `kernels.py` keeps scalar element loads and stores on `v` and `y`. Because `Dk >= 16`, `q`, `k`, `state`, and vector `g` always hold at least `16` elements and stay in `device` memory.
- **Odd `Dv` tails and masks:** When `Dv` is not divisible by `(32 / LPR) * RPL` (for example `Dv = 100`), out-of-range row indices are clamped to `Dv - 1` for safe loads and masked off (`if (ok[r])`) on `y` and `state_out` stores. Masked timesteps (`!mask[b, t]`) zero `y` and carry `state` untouched across uniform SIMD branches so `simd_shuffle_xor` never executes under divergent control flow.
- **Grid occupancy on small heads:** On shapes with few heads and small `Dv` (such as `Dk=64, Dv=64, B=2, Hv=8`), clamping `threadgroup.y` so total threadgroups reach at least 32 (`waves >= 1.0` on 32-core M4 Max) prevents `UNDER_OCCUPIED_GRID` stalls.
- **Recurrence special-value stability:** The delta state transition `g * (I - beta * k k^T)` blows up exponentially as `(-10^6)^T` if a test scales `k` or `g` by `100x`. Special-value verification in `task.py` therefore scales `q, v, state` by `100x` and `1000x` while testing `g in (0, 1]` and `beta in [0, 2]` (including `g=1, beta=2`, zeros, and `1e-4` underflow), matching the model's `normalize_qk` contract.
