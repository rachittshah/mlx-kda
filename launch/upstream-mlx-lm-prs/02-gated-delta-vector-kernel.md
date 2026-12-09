# PR 02: gated delta vector kernel

Suggested PR title:

```text
gated_delta: register-tiled Metal kernel for vector gates, masks and non-128 Dk
```

Patch: `examples/gated_delta_kda/upstream_mlx_lm.patch` (270 lines, applies with `patch -p1 --fuzz=0`).

Before you file, fill in the one `<...>` placeholder under "Correctness". Paste everything below the line into the pull request body.

---

## Summary

This adds a second Metal kernel to `mlx_lm/models/gated_delta.py` for the cases the packed scalar-gate kernel does not cover: vector gates (`g: [B, T, Hv, Dk]`, as used by Kimi-Linear and KDA style models), masked sequences, and key dims other than 128. Today those cases fall back to `_make_gated_delta_kernel`.

The patch adds `_make_gated_delta_kda_kernel` and one `elif kda_eligible:` branch in the dispatch. The packed kernel is still checked first and is not touched. The existing fallback kernels stay in the file and still handle anything the new branch does not accept.

On an M4 Max, prefill at `T = 256` is 2.90x faster warm and 2.08x faster cold. One holdout shape with an odd `Dv` is 0.97x cold, listed under known limits.

The diff is also available as `examples/gated_delta_kda/upstream_mlx_lm.patch` in [mlx-kda](https://github.com/rachittshah/mlx-kda).

## Why the stock kernel is slow

The fallback launches one 32-lane simdgroup per value row. Each of those simdgroups loads the same `q`, `k` and `g` vectors for the step, so with `Dv = 128` every head reloads them 128 times per token.

That redundancy also explains an odd result in the table below: the stock kernel is slower warm than cold on prefill (517.99 us warm against 388.66 us cold at `T = 256`). Pipelined calls on the same input addresses contend for the same cache lines 128 times over.

## What the new kernel does

- It tiles the state in registers in two dimensions. For `Dk = 128`, 16 lanes share a value row and each lane holds 4 consecutive rows, so one simdgroup covers 8 rows and each `q`, `k`, `g` load is reused across them. That is 8x fewer reloads per head.
- It reduces the dot products across the 16 lanes with a 4-level `simd_shuffle_xor` on a packed `float4`, or with one `simd_sum` when a row spans all 32 lanes (`Dk = 256`).
- It reads and writes 4 elements at a time through `packed_float4`, `packed_half4` and `packed_bfloat4`.
- It emits loop-free source when `T == 1`, so decode does not pay for a one-iteration loop.

`_kda_select_tile(T, Dk, Dv)` picks the tile from the shape. The compiled kernels are cached per tile and dtype combination with `lru_cache`.

## Results

Hardware: Apple M4 Max 32-core GPU, 36 GB, MLX 0.32.5, mlx-lm 0.32.2, battery power.

The baseline is the stock fallback kernel (`_make_gated_delta_kernel`), copied verbatim from mlx-lm. Warm means the same inputs on every call. Cold means the calls rotate through a ring of distinct input sets of at least 192 MiB, which is more than 5x the 36 MB system-level cache. Times are microseconds per call.

| Workload | Run | Warm stock (us) | Warm new (us) | Warm speedup | Cold stock (us) | Cold new (us) | Cold speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| `prefill_t256` | independent re-measure | 517.11 | 178.23 | 2.90x | 383.92 | 184.84 | 2.08x |
| `prefill_t256` | `benchmark.csv` | 517.99 | 169.85 | 3.05x | 388.66 | 181.24 | 2.14x |
| `decode_b1_t1` | `benchmark.csv` | 11.70 | 7.40 | 1.58x | 13.09 | 11.62 | 1.13x |
| `holdout_dk64_t37_masked` | `benchmark.csv` | 24.10 | 6.01 | 4.01x | 19.59 | 7.08 | 2.77x |
| `holdout_dv100_odd` | `benchmark.csv` | 7.70 | 6.06 | 1.27x | 7.60 | 7.87 | 0.97x |

`prefill_t256` is `B = 1, T = 256, Hk = 4, Hv = 16, Dk = 128, Dv = 128` in bfloat16.

Read the cold column first. The warm ratio is inflated by the stock kernel's cache contention, which a model does not see once its inputs come from DRAM.

## Correctness

- All five `mlx-kda verify` gates pass on unseen seeds against a float32 reference: accuracy over several seeds and holdout shapes, strided and non-contiguous views, a NaN canary that guards against out-of-bounds writes, special values (zeros, huge values, -inf), and bitwise determinism.
- The example directory has 86 pytest cases and they pass.
- The audit caught one dtype bug before merge. An earlier draft cast a float32 `beta` down to bfloat16, and the final state error rose from 1.31e-7 to 1.59e-3. The patch leaves `beta` in its own dtype and only casts unsupported dtypes to float32.
- mlx-lm test suite on this branch: `<paste the result of python -m unittest discover tests/>`

## Fallbacks and what is unchanged

- The packed scalar-gate kernel is checked first, exactly as before.
- The new branch runs only when the inputs are not empty, `Dk >= 16`, `Dk % 4 == 0`, and the input, gate and state dtypes are each float32, float16 or bfloat16. It also respects `allow_packed` and `_ENABLE_GDN_PACKED`, so the existing switch turns it off.
- Everything else falls through to the current vector and masked fallback kernels, which this patch does not modify.
- Inside the new branch, `k` and `v` are cast to the dtype of `q` if they differ, and a non-boolean mask is cast to bool.
- The public functions and their signatures are unchanged.

## Known limits

- `holdout_dv100_odd` (`Dv = 100`) is 0.97x cold. That `Dv` is not a multiple of the 8 rows a simdgroup covers, so the shape takes the padded path. I have not confirmed that the padding is the cause.
- Single-token decode gains less than prefill: 1.58x warm and 1.13x cold at batch 1. Batched decode is close to the memory bandwidth limit and gains less still; the CSV has the row.
- I measured one machine, an M4 Max on battery. The tile sizes come from sweeps on that GPU, where tiles above 64 state floats per lane spilled registers and ran slower than stock. Other Apple GPUs may want different tiles.
- The kernel source is generated in Python and specialized per shape class, so a model with unusual head dims compiles a new kernel on first use.

## Reproduce

The kernel, the stock wrapper, the FP32 reference and the benchmark driver are in [`examples/gated_delta_kda`](https://github.com/rachittshah/mlx-kda/tree/main/examples/gated_delta_kda).

```bash
git clone https://github.com/rachittshah/mlx-kda && cd mlx-kda
uv sync
uv run mlx-kda hardware
uv run pytest examples/gated_delta_kda
uv run mlx-kda verify examples/gated_delta_kda --json
uv run python examples/gated_delta_kda/bench.py --csv gated_delta_bench.csv
```

`bench.py` interleaves the stock kernel and the new one round by round, warm and cold, and reports the median.

Coding agents drafted this kernel in mlx-kda and a second agent audited the branch before merge. `candidates.jsonl` in the example directory logs the layouts that were tried and rejected.
