---
name: mlx-kernel-wiki
description: Pattern library of working mx.fast.metal_kernel MSL idioms for Apple Silicon (M1 to M5). Use it when writing or optimizing custom MLX Metal kernels, porting CUDA or Triton kernels to Metal, implementing reductions, softmax, RMSNorm, simdgroup matmul tiles, register-resident recurrent state (linear attention, gated delta rule), vectorized or int4/int8 quantized loads, and when reviewing a kernel benchmark claim for cache, fast-math, shape, stride or out-of-bounds traps.
---

# MLX kernel wiki

Working `mx.fast.metal_kernel` patterns for Apple GPUs, from M1 (G13) to M5 (G17). Every code block in the artifacts compiled and ran on an M4 Max with MLX 0.32.5 and matched a pure MLX reference. Copy the closest pattern, change the math, and keep the guards.

## How to use this skill

1. Find the artifact for your kernel shape in the table at the end of this page.
2. Copy the full block (kernel source, wrapper, reference check). Keep the reference check as your first test.
3. Change one thing at a time and re-run the check after each change.
4. Before you claim a speedup, read artifact 05 and run the candidate through `uv run mlx-kda verify` and `uv run mlx-kda profile`.
5. Wrap any GPU timing you write yourself in `with mlx_kda.lock.gpu_benchmark_lock():`, since several agents share one GPU.

## CUDA to Metal vocabulary

| CUDA | Metal (inside an MLX kernel body) |
|---|---|
| warp (32 threads) | simdgroup (32 threads on every Apple GPU) |
| block | threadgroup |
| `blockIdx` | `threadgroup_position_in_grid` |
| `threadIdx` | `thread_position_in_threadgroup` |
| `blockDim` | `threads_per_threadgroup` |
| `gridDim` | `threadgroups_per_grid` |
| `blockIdx * blockDim + threadIdx` | `thread_position_in_grid` |
| `threadIdx.x % 32` (lane) | `thread_index_in_simdgroup` |
| `threadIdx.x / 32` (warp id) | `simdgroup_index_in_threadgroup` |
| `__shared__ float buf[N]` | `threadgroup float buf[N];` |
| `__syncthreads()` | `threadgroup_barrier(mem_flags::mem_threadgroup)` |
| `__shfl_xor_sync(mask, v, m)` | `simd_shuffle_xor(v, m)` |
| `__shfl_down_sync(mask, v, d)` | `simd_shuffle_down(v, d)` |
| `__shfl_sync(mask, v, src)` | `simd_shuffle(v, src)` or `simd_broadcast(v, src)` |
| warp reduce with shuffles | `simd_sum(v)`, `simd_max(v)`, `simd_min(v)` |
| warp scan | `simd_prefix_exclusive_sum(v)` |
| `atomicAdd(&p[i], v)` | `atomic_fetch_add_explicit(&p[i], v, memory_order_relaxed)` with `atomic_outputs=True` |
| `float4` load via `reinterpret_cast` | `((const device float4*)x)[i]` or `vec<T, 4>` |
| `wmma` 16x16x16 fragment | `simdgroup_matrix<T, 8, 8>` with `simdgroup_multiply_accumulate` |
| `__expf`, `--use_fast_math` | `compile_options={"math_mode": "fast"}` (see artifact 05 first) |
| launch `<<<blocks, threads>>>` | `grid=` total threads (dispatchThreads), `threadgroup=` threads per group |

Hardware numbers that matter for tuning: simdgroup width 32, at most 1024 threads per threadgroup, 32 KB of threadgroup memory, 128 FP32 ALUs per GPU core. M3 and later allocate registers and threadgroup memory dynamically (Dynamic Caching), so occupancy behaves differently from M1 and M2. A pipeline that uses many registers reports `maxTotalThreadsPerThreadgroup` below 1024; measure it per chip with `introspect_pipeline` instead of assuming a threshold.

## Names MLX detects in a body

MLX adds a parameter to the generated signature only when your body text mentions its name:

- Thread position: `thread_position_in_grid`, `thread_position_in_threadgroup`, `threadgroup_position_in_grid`, `thread_index_in_threadgroup` (all `uint3` except the last, which is `uint`).
- Sizes: `threads_per_threadgroup`, `threadgroups_per_grid`, `grid_size` (`uint3`), `threads_per_simdgroup`, `simdgroups_per_threadgroup` (`uint`).
- Simdgroup position: `simdgroup_index_in_threadgroup`, `thread_index_in_simdgroup` (`uint`).
- Per input `x`: `x_shape` (`int*`), `x_strides` (`int64_t*`, in elements), `x_ndim` (`int`).
- Helper: `elem_to_loc(index, x_shape, x_strides, x_ndim)` maps a row-major index to a strided offset.

Outputs get no `_shape` parameter. Pass sizes as scalar inputs: a Python `int` arrives as `const constant int32_t&`, a Python `float` as `const constant float&`. Print the generated source with `verbose=True` on the call.

## Minimal working example

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

axpy = mx.fast.metal_kernel(name="axpy", input_names=["x", "y", "a", "n"], output_names=["out"],
    source="uint i = thread_position_in_grid.x; if (i >= uint(n)) return; out[i] = T(a * float(x[i]) + float(y[i]));")
with gpu_benchmark_lock():
    x, y = mx.random.normal((1000,)), mx.random.normal((1000,))
    out = axpy(inputs=[x, y, 2.0, x.size], template=[("T", x.dtype)], grid=(x.size, 1, 1),
               threadgroup=(256, 1, 1), output_shapes=[x.shape], output_dtypes=[x.dtype])[0]
    assert mx.allclose(out, 2.0 * x + y)
```

`grid` counts threads in total, the same as Metal `dispatchThreads`; MLX runs exactly `x.size` threads here, and the last threadgroup is partial. Build the kernel object once at module scope and reuse it.

## Rules that apply to every pattern

- Accumulate in `float` for `half` and `bfloat16` inputs; cast back on store with `T(v)`.
- Do not `return` early in a kernel that later calls `simd_*` collectives or `threadgroup_barrier`. Mask the value with 0 or `-INFINITY` instead.
- Keep the default `math_mode="safe"` for anything that can see `-inf` or NaN, unless gate 4 passes with the faster mode.
- Inputs with fewer than 8 elements arrive in the `constant` address space. Use `auto` for derived pointers, and route tiny inputs away from `const device vec<T, 4>*` casts.
- Contiguous views such as `x[1:]` reach the kernel at their element offset, so vector loads can be misaligned. Check `ulong(x) % sizeof(vec<T, 4>)`.
- With `ensure_row_contiguous=False`, index through `elem_to_loc` or the strides.
- With `atomic_outputs=True`, always pass `init_value`.

## Artifacts

| File | Use it for |
|---|---|
| [artifacts/01-mlx-metal-kernel-idioms.md](artifacts/01-mlx-metal-kernel-idioms.md) | generated signatures from `verbose=True`, shape and stride parameters, templates, `header=`, `elem_to_loc`, atomics and `init_value`, `math_mode`, grid semantics, module-scope caching, `mx.compile`, CPU fallback |
| [artifacts/02-simdgroup-collectives-and-reductions.md](artifacts/02-simdgroup-collectives-and-reductions.md) | `simd_sum`, `simd_max`, prefix sums, `simd_shuffle_xor` butterflies, two-level threadgroup reductions, online softmax with `-inf` masks, RMSNorm |
| [artifacts/03-simdgroup-matrix-and-register-tiling.md](artifacts/03-simdgroup-matrix-and-register-tiling.md) | `simdgroup_matrix` load, store and multiply-accumulate, a tiled matmul, register-resident state for linear attention and gated delta rule recurrences |
| [artifacts/04-vectorized-loads-and-quantization.md](artifacts/04-vectorized-loads-and-quantization.md) | `vec<T, 4>` loads, alignment and tail handling, int4 and int8 dequantization, a fused int4 matrix-vector product |
| [artifacts/05-reward-hacking-and-verification-traps.md](artifacts/05-reward-hacking-and-verification-traps.md) | five benchmark traps (SLC cache, fast math, hardcoded shapes, strides, out-of-bounds loads) with reproducers and the verifier gate that catches each |
| [artifacts/06-autograd-vjp-and-simdgroup-mma.md](artifacts/06-autograd-vjp-and-simdgroup-mma.md) | differentiable `@mx.custom_function` forward + Metal `.vjp` backward kernels (Gate 6 `vjp_grad`), ragged-safe `simdgroup_matrix` 8x8 MMA staging, and `mlx-kda init --template` scaffolds |

For measurement and diagnosis (roofline, DRAM-cold timing, occupancy tags), use the companion `metal-profile-skill`.
