# PR 03: Kimi-K3 attn_res_combine

Suggested PR title:

```text
kimi_k3: single-pass attn_res_combine Metal kernel with 16-byte loads
```

Patch: `examples/kimi_k3_attn_res/upstream_mlx_lm.patch` (413 lines, applies with `patch -p1 --fuzz=0`).

Before you file, fill in the one `<...>` placeholder under "Correctness". Paste everything below the line into the pull request body.

---

## Summary

This rewrites the Metal kernel behind `attn_res_combine` in `mlx_lm/models/kimi_k3/kernels.py`. The signature, including `use_kernel=True`, is unchanged, and `_attn_res_combine_reference` is untouched.

There are two separate changes in the patch, and I would rather be clear about which one buys what:

- A new shader that reads `raw` once and uses 16-byte loads. It is 1.59x faster warm and 1.51x faster cold on `K = 16, N = 128, D = 7168` in bfloat16.
- `mx.compile` tracing for decode calls (`N <= 16`). It gives 1.26x to 1.33x at decode. That gain comes from the tracing and the shader does not contribute to it.

The diff is also available as `examples/kimi_k3_attn_res/upstream_mlx_lm.patch` in [mlx-kda](https://github.com/rachittshah/mlx-kda), cut against `main` at `3c5fda5`.

## Why the stock kernel is slow

1. It reads `raw[K, N, D]` twice. Pass 1 projects every stream with `w_eff`, a threadgroup barrier computes the softmax, and pass 2 reads the same tensor again for the weighted sum. At `K = 16, N = 512, D = 7168` in bfloat16, `raw` is 117.4 MB, which is 3.26x the 36 MB system-level cache, so the second pass comes from DRAM again.
2. It loads `raw` and `partial` one 2-byte scalar at a time, and thread 0 reduces the simdgroup totals serially before the softmax.
3. At decode the GPU work is small, and building the call eagerly in Python on every token costs more than the kernel.

## What the new kernel does

- It loads 16 bytes at a time: 8 half-precision elements as a `Pair8` (two `vec<T, 4>`), or one `float4`. When `D` is not divisible by the vector width it picks a narrower vector, and when a view is misaligned at runtime it falls back to scalar loads.
- It reads `raw` once. Each thread keeps its `raw` vectors in registers in the input dtype when `K * M * V * itemsize` is at most 256 bytes per thread, which covers `K = 8, D = 4096` and `K = 16, D = 7168`. Larger shapes keep the two-pass read.
- It sizes the threadgroup from the shape, up to 1024 threads.
- It computes the softmax with one barrier and a `simd_sum` reduction, so every thread has the weights in registers and thread 0 no longer does a serial reduction.
- It traces decode calls (`N <= 16`) with `mx.compile` and keeps larger `N` eager, so prompts of varying length do not retrace.

## Results

Hardware: Apple M4 Max 32-core GPU, 36 GB, MLX 0.32.5, mlx-lm 0.32.2, battery power.

The baseline is the kernel on `main` at `3c5fda5`, copied verbatim and called eagerly. Warm means the same inputs on every call. Cold means the calls rotate through a ring of distinct buffers of at least 192 MiB, which is more than 5x the 36 MB system-level cache. Times are microseconds per call, from equal-iteration 2-way runs (stock against this PR, alternating order). The mlx-kda repo records them in `launch/neon-audit-measurements.md`.

| Workload | Warm stock (us) | Warm new (us) | Warm speedup | Cold stock (us) | Cold new (us) | Cold speedup |
|---|---:|---:|---:|---:|---:|---:|
| `K16_N128_D7168` bfloat16 (prefill) | 115.35 | 72.45 | 1.59x | 250.21 | 166.02 | 1.51x |
| `K16_N512_D7168` bfloat16 (prefill) | 1385.38 | 1087.38 | 1.27x | 1362.38 | 1110.86 | 1.23x |

Decode at `N <= 16` is 1.26x to 1.33x faster than the eager stock call, over the warm and cold rows. See the first known limit before reading much into that.

## Correctness

- The worst error is 0.388 of tolerance against a float32 CPU oracle. In bfloat16 the absolute error stays at or below 1.56e-2.
- The example directory has 70 pytest cases and they pass.
- All five `mlx-kda verify` gates pass on unseen seeds: accuracy over several seeds and holdout shapes, strided and non-contiguous views, a NaN canary that guards against out-of-bounds writes, special values (zeros, huge values, -inf), and bitwise determinism.
- The audit caught two bugs before merge. An earlier draft read a bfloat16 `w_eff` through a `reinterpret_cast` to `float4*`, which gave an error of 3.02 and read 2x past the buffer. It also returned NaN when `raw` and `partial_sum` had different dtypes. In this patch `w_eff` is cast to float32 before the kernel runs, and mixed dtypes take the reference path.
- mlx-lm test suite on this branch: `<paste the result of python -m unittest discover tests/>`

## Fallbacks and what is unchanged

- The public signature is unchanged and `use_kernel=False` still selects the reference.
- The kernel runs only when Metal is available, the default device is the GPU, `partial_sum` is float32, float16 or bfloat16, `raw` has the same dtype, `raw` is not empty, and `K` is at most `_MAX_K_SHM` (250, set by the 32 KB threadgroup memory limit).
- Every other case calls `_attn_res_combine_reference`, which this patch does not modify.
- Prefill (`N > 16`) is dispatched eagerly, as it is today.

## Known limits

- The decode gain is from `mx.compile`. In my runs the stock kernel wrapped in `mx.compile` reaches about the same decode time, and the new kernel without `mx.compile` matches eager stock. If you would prefer that as its own small pull request, I can split it out.
- The table uses equal-iteration 2-way runs. The 7-way sweep in the example's `benchmark.csv` ran on battery with background CPU load and is noisier. It has prefill cold rows below 1.0x on min time at `K = 8, D = 4096`. The CSV is in the repo so you can see them.
- The prefill gain shrinks as `N` grows: 1.59x warm and 1.51x cold at `N = 128`, 1.27x warm and 1.23x cold at `N = 512`.
- I measured one machine, an M4 Max on battery. The 256 byte register budget and the thread counts come from that GPU.
- The MSL uses templates and `if constexpr`, and silences the C++17 extension warning with a pragma. Say so if you would rather not have that in the tree.
- `mx.compile` keeps one traced function per `eps` value.

## Reproduce

The kernel, the verbatim baseline, the FP32 oracle and the benchmark driver are in [`examples/kimi_k3_attn_res`](https://github.com/rachittshah/mlx-kda/tree/main/examples/kimi_k3_attn_res).

```bash
git clone https://github.com/rachittshah/mlx-kda && cd mlx-kda
uv sync
uv run mlx-kda hardware
uv run pytest examples/kimi_k3_attn_res
uv run mlx-kda verify examples/kimi_k3_attn_res --json
uv run python examples/kimi_k3_attn_res/bench.py --csv kimi_bench.csv
```

With no extra flags `bench.py` times only the stock kernel and the new one, warm and cold. Add `--candidates` to include the rejected designs.

Coding agents drafted this kernel in mlx-kda and a second agent audited the branch before merge. `candidates.jsonl` in the example directory logs every candidate, including the rejected ones.
