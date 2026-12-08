# Vector-Gated DeltaNet / Kimi Delta Attention (KDA) Metal Kernel

Register-tiled Apple Metal replacement for the generic fallback in `mlx_lm/models/gated_delta.py` (`ml-explore/mlx-lm 0.32.2`, MLX `0.32.5`).

In `mlx-lm 0.32.2`, Apple's packed kernel only handles unmasked scalar gates at `Dk == 128`. Every vector-gated workload (`g: [B, T, Hv, Dk]`, used in `Kimi-Linear` and KDA architectures), every padded sequence (`mask: [B, T]`), and every non-128 `Dk` (`Qwen3.5`, `kev-9b`, and custom head dims) falls back to `_make_gated_delta_kernel`, which:

1. Launches one 32-lane SIMD-group per single `(b, hv, dv_idx)` value row (`128` separate SIMD-groups per head for `Dv = 128`).
2. Reloads `q[t, hk, 0..Dk-1]`, `k[t, hk, 0..Dk-1]`, and vector gate `g[t, hv, 0..Dk-1]` from memory `Dv` times per step (`113x` traffic amplification at `T=256`).
3. Runs two 5-level `simd_sum` reductions per row and token with scalar element loops.

## Kernel Design (`kernels.py`)

`gated_delta_kda` keeps all state elements in float32 registers across the recurrence while flipping the tile geometry to reuse `q, k, g` loads across rows:

- **2D register tiling (`LPR x RPL`):** Each 32-lane SIMD-group splits into `32 / LPR` row groups. For `Dk = 128`, `LPR = 16` lanes share a row (`VPL = 8` key columns per lane) and each lane holds `RPL = 4` consecutive value rows (`32` state floats per lane, `8` rows per SIMD-group). Every `q, k, g` load is reused across 4 rows in registers, cutting per-head reloads by `8x` vs stock.
- **4-level packed XOR shuffle reductions:** `acc[0..3]` and `out[0..3]` are packed into a `float4` and reduced across `LPR = 16` lanes in 4 `simd_shuffle_xor` steps (`1, 2, 4, 8`), or one `simd_sum` when `LPR = 32` (`Dk = 256`).
- **4-wide native vector IO & loop-free decode:** Uses `packed_float4`, `packed_half4`, and native Metal `packed_bfloat4` loads/stores (guarded when `v.size < 8` so MLX `constant` buffers stay safe), emits loop-free source when `T == 1`, balances `tg_y` for >= 32 threadgroups on small heads, and caches the resolved dispatch tuple in `@lru_cache`.

## Measured Results on Apple M4 Max (32-core GPU, 36 GB)

Measured on December 8, 2026 in `benchmark.csv` under `mlx_kda.lock.gpu_benchmark_lock()` with interleaved rounds (`bench.py`, `Battery` power state). Cold runs rotate through freshly allocated input buffer rings of `192.0-194.6 MB` (`> 5x` the 36 MB M4 Max SLC).

| Workload | Shape (`B, T, Hk/Hv, Dk, Dv`) | Warm Stock (us) | Warm KDA (us) | Warm Speedup | Cold Stock (us) | Cold KDA (us) | Cold Speedup | Cold Ring (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `decode_b1_t1` | `1, 1, 4/16, 128, 128` (`bf16`) | 11.70 | 7.40 | **1.58x** | 13.09 | 11.62 | **1.13x** | 192.6 |
| `decode_b4_t1` | `4, 1, 8/32, 128, 128` (`bf16`) | 33.79 | 31.23 | **1.08x** | 68.95 | 65.00 | **1.06x** | 194.6 |
| `prefill_t64` | `1, 64, 4/16, 128, 128` (`bf16`) | 133.20 | 49.99 | **2.66x** | 110.44 | 51.43 | **2.15x** | 193.3 |
| `prefill_t256` | `1, 256, 4/16, 128, 128` (`bf16`) | 517.99 | 169.85 | **3.05x** | 388.66 | 181.24 | **2.14x** | 193.8 |
| `holdout_dk64_t37_masked` | `2, 37, 2/8, 64, 64` (`bf16`, mask) | 24.10 | 6.01 | **4.01x** | 19.59 | 7.08 | **2.77x** | 192.1 |
| `holdout_dv100_odd` | `1, 19, 2/4, 128, 100` (`bf16`, mask) | 7.70 | 6.06 | **1.27x** | 7.60 | 7.87 | 0.97x | 192.1 |
| `holdout_dk256_gqa8` | `2, 16, 1/8, 256, 96` (`fp16`) | 60.43 | 34.99 | **1.73x** | 39.00 | 23.85 | **1.64x** | 192.0 |

Why `decode_b4_t1` saturates near 1.06x-1.08x: it reads 8.39 MB and writes 8.39 MB of float32 state (`16.92 MB` algorithmic bytes total) for a single token step, hitting the unified memory bandwidth wall of the M4 Max. On prefill workloads (`prefill_t64`, `prefill_t256`, `holdout_dk256_gqa8`), stock warm runs slower than stock cold because pipelining many calls on the same input addresses amplifies cache-bank contention across stock's `128x` redundant `q/k/g` reads, whereas `gated_delta_kda` stays faster warm than cold.

## What Else Was Tested (`candidates.jsonl`)

- **Upstream scalar-gate packed layout (`LPR=4, RPL=1`) on vector gates:** Regressed to `0.79x` on `decode_b1_t1` and `0.86x` on `prefill_t256` because every lane loaded `32` elements of `g`, `k`, and `q` for one row with zero reuse.
- **Tiles above 64 state floats per lane (`LPR=32, RPL=20` = 80 floats; `RPL=4, LPR=4` = 128 floats):** Regressed to `0.36x-0.58x` due to register spilling on `applegpu_g16s`.
- **Double-buffered threadgroup SRAM staging (`NSG=4, TC=4, NBUF=2`):** Reached `2.59x` warm / `1.78x` cold on `prefill_t256` and `1.33x` warm on `decode_b1_t1`, but trailed pure `LPR=16, RPL=4` register tiling because of the per-chunk barriers and shared-memory output staging.
- **One-pass dual-dot algebra and split `float4` accumulators:** Slowed prefill by ~10% and ~7% respectively by adding live accumulator registers inside the serial token loop.

## Usage and Files

```bash
.venv/bin/python -m pytest examples/gated_delta_kda/test_gated_delta_kda.py -q
.venv/bin/python examples/gated_delta_kda/bench.py --csv examples/gated_delta_kda/benchmark.csv
```

- `baseline.py`: Stock `mlx-lm` `gated_delta_kernel` wrapper, pure FP32 `reference_gated_delta` oracle, and realistic input generator.
- `kernels.py`: Register-tiled `gated_delta_kda` kernel, shape dispatch (`select_tile`), and Metal PSO MSL builder (`build_dispatch_msl`).
- `task.py`: `KernelTask` (`get_task()`) for `mlx-kda verify` and `mlx-kda profile`.
- `bench.py` / `benchmark.csv`: Locked SLC-warm and >= 192 MB DRAM-cold benchmark driver and measured results.
- `candidates.jsonl`, `docs/plan.md`, `docs/draft.md`: Optimization log, roofline math, and rejected hypotheses.
- `upstream_mlx_lm.patch`: Clean `patch -p1` diff against `mlx_lm/models/gated_delta.py` (in `mlx-lm 0.32.2`, the gated delta kernels reside under `mlx_lm/models/`).
- `test_gated_delta_kda.py`: Correctness suite across `bfloat16`/`float16`/`float32`, unseen seeds, `T=512`, strided/transposed views, canary guards, explicit masks, tiny `v` buffers, and speedup sanity.
