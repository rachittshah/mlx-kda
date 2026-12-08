# Optimization Plan: Vector-Gated DeltaNet / KDA on Apple M4 Max

Target upstream file: `mlx_lm/models/gated_delta.py` (`ml-explore/mlx-lm` `0.32.2`, MLX `0.32.5`).
Target architectures (December 2026): `Kimi-Linear`, `Qwen3.5-0.8B/2B/4B/9B`, and `kev-9b` hybrid linear-attention models.

## 1. Baseline Bottleneck Analysis

In `mlx-lm 0.32.2`, `_make_gated_delta_packed_kernel` only runs when `mask is None`, `g.ndim == 3` (scalar gate), `Dk == 128`, `Dv % 8 == 0`, and `g.dtype == state.dtype == mx.float32`.
Every vector-gated call (`g: [B, T, Hv, Dk]`, as in Kimi Delta Attention), every padded prefill (`mask is not None`), and every `Dk != 128` shape falls back to `_make_gated_delta_kernel`:

1. **Grid geometry:** `grid = (32, Dv, B * Hv)`, `threadgroup = (32, 4, 1)`. Each 32-lane SIMD-group handles a single `(b, hv, dv_idx)` value row (`128` independent SIMD-groups per head for `Dv = 128`).
2. **Redundant `q, k, g` loads:** Every one of the `Dv` SIMD-groups reloads the full `q[t, hk, 0..Dk-1]`, `k[t, hk, 0..Dk-1]`, and vector gate `g[t, hv, 0..Dk-1]` from device/cache memory on every token step.
   For `prefill_t256` (`B=1, T=256, Hk=4, Hv=16, Dk=128, Dv=128`, `bfloat16` q/k, `float32` g):
   - True algorithmic bytes per token across 16 heads (reading `q, k` 4-to-16 GQA and `g` once per head):
     `q,k = 2 * 4 * 128 * 2 = 2.0 KiB`, `g = 16 * 128 * 4 = 8.0 KiB`, `v,y = 2 * 16 * 128 * 2 = 8.0 KiB` -> **18.0 KiB/token** (`4.5 MiB` across `256` tokens + `2.0 MiB` state R/W = **6.5 MiB / 6.82 MB total**).
   - Stock fallback bytes requested per token across `Dv = 128` SIMD-groups:
     Each head reloads `q (256B) + k (256B) + g (512B) = 1024 B` **128 times**, requesting `16 * 128 * 1024 B = 2.0 MB/token`, or **512 MB** across `256` tokens (113x amplification of `q, k, g` traffic).
3. **Reduction overhead & scalar loads:** Each token step runs two full 32-lane `simd_sum` calls (5 butterfly stages each) per single `Dv` row, while loading `state`, `q`, `k`, and `g` element-by-element in scalar `for (int i = 0; i < n_per_t; ++i)` loops instead of 4-wide `float4` / `packed_bfloat4` loads.
4. **Arithmetic intensity vs M4 Max roofline (32-core GPU, 36 MB SLC, 410 GB/s AC peak, 14.7 TFLOP/s FP32):**
   - `decode_b4_t1` (`B=4, T=1, Hv=32, Dk=128, Dv=128`): `16.92 MB` (`16.14 MiB`) algorithmic bytes (`16.78 MB` state R/W + `0.15 MB` activations) vs `14.7 MFLOPs` -> `AI = 0.87 FLOP/byte` (deeply memory-bandwidth bound; 16.78 MB state R/W sets a hard ~41 us AC / ~52-65 us low-power DRAM floor).
   - `prefill_t256` (`B=1, T=256, Hv=16, Dk=128, Dv=128`): `6.8 MB` algorithmic bytes vs `470.8 MFLOPs` -> `AI = 69.0 FLOP/byte`, yet the recurrence across `t = 0..255` is strictly sequential per `(b, hv, dv)` row (`256` serial dependent steps). Latency on the serial chain (device loads + two 5-level reductions per step) dominates wall time.

## 2. Ranked Candidate Hypotheses

| Rank | Hypothesis | Expected Mechanism | Risk / Watch-out |
|---:|---|---|---|
| **H1 (Primary)** | **2D Register Tiling (`LPR x RPL`) + Vectorized `packed_*4` IO** | Partition 32 lanes into `32/LPR` row groups (`LPR=16, VPL=8` for `Dk=128`) and give each lane `RPL=4` consecutive value rows (`32` state floats/lane). Cuts `q/k/g` loads by `8x` vs stock and `4x` per lane, cuts reductions from 5 stages to 4 packed `float4` XOR shuffles, and issues `packed_bfloat4`/`half4`/`float4` IO plus a loop-free `T=1` specialization. | Register spilling if `RPL * VPL >= 80` floats/lane; alignment/constant-address-space edge cases on tiny `v` (`< 8` elements). |
| **H2** | **Threadgroup-Staged Double-Buffered (`TC=4, NBUF=2`) + Direct Decode** | Cooperatively load `TC` steps of `q, k, g, v, beta` once per head into 32 KB threadgroup SRAM, barrier, and run `TC` recurrence steps out of SRAM with `LPR=8, RPL=2, NSG=4`. | Two `threadgroup_barrier` calls per `TC` chunk + threadgroup `sy` staging may outweigh the L1 cache hit rate of H1. |
| **H3** | **Upstream Packed (`LPR=4, RPL=1`) Adapted to Vector Gates** | Reuse upstream's scalar-gate `LPR=4, RPL=1` (32 state floats/lane, 2 shuffles) directly for vector gates. | Zero `q/k/g` reuse across rows (`RPL=1`): every lane loads `32` `g`, `32` `k`, and `32` `q` values for one row, likely slower than stock. |
| **H4** | **Single-Pass Dual-Dot Algebra (`y = S'q + delta * (k . q)`)** | Compute `S'.k`, `S'.q`, and `k.q` in one loop and one reduction tree so `S += delta * k^T` leaves the `y` critical path. | Doubles live dot-product accumulators inside the serial loop; extra register pressure could negate the shorter shuffle chain. |

## 3. Verification and Benchmark Protocol

- **Correctness:** Compare against a pure FP32 recurrence (`reference_gated_delta`) and stock `mlx-lm` across unseen seeds (`42, 1337, 9999`), `bfloat16`/`float16`/`float32`, masks (`T=1`, mid-sequence holes, fully masked rows), non-power-of-two `Dv`, `Dk in {32, 48, 64, 96, 128, 256}`, strided/transposed views, canary guard buffers, and determinism (`verify_task` 5 gates).
- **Performance:** All GPU runs serialized via `mlx_kda.lock.gpu_benchmark_lock()`, timing both SLC-warm and `>= 192 MB` distinct-buffer DRAM-cold rings in interleaved rounds.
