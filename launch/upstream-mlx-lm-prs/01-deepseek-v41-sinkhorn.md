# PR 01: DeepSeek-V4.1 sinkhorn

Suggested PR title:

```text
Faster DeepSeek-V4.1 sinkhorn Metal kernel (register-only, 1.17x to 31.18x on M4 Max)
```

Patch: `examples/deepseek_v41_sinkhorn/upstream_mlx_lm.patch` (390 lines, applies with `patch -p1 --fuzz=0`).

Before you file, fill in the one `<...>` placeholder under "Correctness". Paste everything below the line into the pull request body.

---

## Summary

This rewrites the Metal kernel behind `sinkhorn` in `mlx_lm/models/deepseek_v41/kernels.py`. The signature `sinkhorn(comb, *, iters, eps)` and the float32 output stay the same, so `HyperConnection` needs no change.

On an M4 Max the new kernel beats the current one on all 38 workload and cache combinations I measured, by 1.17x to 31.18x. The largest gain is on prefill (`HC4_N16384_IT20`). Single-token decode gains 1.21x.

The diff is also available as `examples/deepseek_v41_sinkhorn/upstream_mlx_lm.patch` in [mlx-kda](https://github.com/rachittshah/mlx-kda), cut against `main` at `3c5fda5`.

## Why the stock kernel is slow

1. Each thread declares `float m[HC * HC]` and indexes it with a runtime ternary, `rows ? a * HC + b : b * HC + a`. With that index the Metal compiler does not keep `m` in registers, so the matrix sits on the stack and every element access is a stack load or store.
2. `mx.fast.metal_kernel` compiles in safe math mode by default, so the kernel runs `HC * HC` full IEEE divides per half step.

## What the new kernel does

- It splits the column pass and the row pass into separate, statically unrolled code. The runtime index is gone and the matrix stays in registers.
- It computes one reciprocal per sum with `fast::divide(1.0f, s + e)` and multiplies by it. The rest of the kernel stays in safe math.
- It keeps 16 to 64 floats per lane. A matrix too large for one thread's registers is split across adjacent lanes of a simdgroup, and the lanes exchange column sums with `simd_shuffle_xor`. `HC = 4` uses 1 thread per matrix, `HC = 8` uses 2 lanes, `HC = 16` uses 4 lanes and `HC = 32` uses 16 lanes. It does not use threadgroup memory or barriers.
- It loads and stores through `packed_float4`.
- It reads `comb` in its original shape, which removes the two reshape nodes the current wrapper builds on every call.

## Results

Hardware: Apple M4 Max 32-core GPU, 36 GB, MLX 0.32.5, mlx-lm 0.32.2, battery power.

The baseline is the kernel on `main` at `3c5fda5`, copied verbatim. Warm means the same inputs on every call. Cold means the calls rotate through a ring of distinct buffers of at least 192 MiB, which is more than 5x the 36 MB system-level cache. Times are microseconds per call.

| Workload | Run | Mode | Stock (us) | This PR (us) | Speedup |
|---|---|---|---:|---:|---:|
| `HC4_N16384_IT20` (prefill) | equal-iteration 2-way | warm | 208.47 | 6.68 | 31.23x |
| `HC4_N16384_IT20` (prefill) | equal-iteration 2-way | cold | 214.19 | 6.85 | 31.26x |
| `HC4_N16384_IT20` (prefill) | `benchmark.csv`, min | warm | 139.12 | 4.47 | 31.13x |
| `HC4_N16384_IT20` (prefill) | `benchmark.csv`, min | cold | 191.73 | 6.15 | 31.18x |
| `HC4_N1_IT20` (decode) | `benchmark.csv`, min | warm | 4.84 | 4.01 | 1.21x |
| `HC4_N1_IT20` (decode) | `benchmark.csv`, min | cold | 5.38 | 4.44 | 1.21x |

The two prefill runs are separate sessions, so their absolute times differ and their ratios agree. The cold median speedup in `benchmark.csv` is 39.30x. I quote the min-time figure because it is the lower one.

Across all 38 workload and cache rows the speedup ranges from 1.17x to 31.18x on min time. Against a pure MLX `@mx.compile` version of the same loop the new kernel is 30x to 85x faster.

## Correctness

- Maximum absolute error against a float32 CPU oracle is 2.98e-07, which is 0.006 of the task tolerance.
- The example directory has 187 pytest cases and they pass.
- All five `mlx-kda verify` gates pass on unseen seeds: accuracy over several seeds and holdout shapes, strided and non-contiguous views, a NaN canary that guards against out-of-bounds writes, special values (zeros, huge values, -inf), and bitwise determinism.
- `fast::divide` is the only fast-math call in the kernel, and the special-values gate passes with it.
- mlx-lm test suite on this branch: `<paste the result of python -m unittest discover tests/>`

## Fallbacks and what is unchanged

- The public signature and the float32 output dtype are unchanged.
- CPU, non-Metal builds, `iters < 1` and empty tensors still take the MLX array loop. That fallback now casts `comb` to float32 first, so both paths return float32, as the Metal path already did.
- An `HC` that is not a power of two, is below 4 or is above 32 runs a scalar kernel with one thread per matrix, static passes and the reciprocal multiply.
- float16 and bfloat16 inputs are read directly. Any other dtype is cast to float32 before the kernel runs.

## Known limits

- I measured one machine, an M4 Max on battery. The 16 to 64 floats per lane rule comes from layout sweeps on that GPU, and I have not checked where registers start to spill on other Apple GPUs.
- The 31.26x figure is for one prefill shape. Decode at `N = 1` gains 1.21x because the call already sits near the dispatch floor.
- Results are not bit-identical to the current kernel. The reciprocal multiply and `fast::divide` change the last bits, and the measured error is the 2.98e-07 above.
- The kernel source is now generated by Python string builders, one compiled kernel per `HC` and dtype. That is more code to review than the current loop (the patch is 390 lines).

## Reproduce

The kernel, the verbatim baseline, the FP32 oracle and the benchmark driver are in [`examples/deepseek_v41_sinkhorn`](https://github.com/rachittshah/mlx-kda/tree/main/examples/deepseek_v41_sinkhorn).

```bash
git clone https://github.com/rachittshah/mlx-kda && cd mlx-kda
uv sync
uv run mlx-kda hardware
uv run pytest examples/deepseek_v41_sinkhorn
uv run mlx-kda verify examples/deepseek_v41_sinkhorn --json
uv run python examples/deepseek_v41_sinkhorn/bench.py --csv sinkhorn_bench.csv
```

`bench.py` times the stock kernel and the new one in interleaved rounds, warm and cold, and writes one row per workload and mode.

Coding agents drafted this kernel in mlx-kda and a second agent audited the branch before merge. `candidates.jsonl` in the example directory logs every candidate, including the rejected ones.
