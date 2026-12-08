# 04 Diagnosis playbook

Look up the tag, read the cause, apply the fix, then run the measurement that confirms it. Every kernel below ran on MLX 0.32.5 and matched a pure MLX reference with `mx.allclose`.

Timings were measured in one session on an M4 Max (32-core GPU, 410 GB/s). The machine was on battery with Low Power Mode on and shared its GPU, so absolute values are slower than a plugged-in run. Each figure is the best median of 3 to 5 interleaved rounds. Re-measure on your chip.

## Lookup table

| Tag | Symptom | Hardware cause | MSL fix |
| --- | --- | --- | --- |
| `UNDER_OCCUPIED_GRID` | `occupancy.waves` under 1. Cold GB/s is a few percent of the DRAM peak at decode shapes. | One threadgroup runs on one core. Fewer threadgroups than cores leaves cores idle. | Index by `threadgroup_position_in_grid` over tiles of the long axis, with 32-thread threadgroups, so every shape launches at least `gpu_cores` threadgroups. |
| `SLC_CACHE_MIRAGE` | Cold median at least 1.25x warm, or warm GB/s above the DRAM peak. | Inputs smaller than the SLC stay cached between launches. | None in the kernel. Time against a ring of distinct clones larger than 3x the SLC, then cut bytes moved. |
| `REGISTER_PRESSURE_CAPPED` | `max_total_threads_per_threadgroup` under 1024. | Each thread holds too many live values for a full threadgroup to fit in the register file. | Spread the state across lanes with `simdgroup_matrix<T, 8, 8>`, or shrink per-thread arrays. |
| `SCALAR_SERIAL_LOOP` | Latency grows linearly with one dimension. `total_threads` is tiny next to the element count. | One thread walks a loop with a carried accumulator while the other 31 lanes of its simdgroup idle. | Stride the loop by 32 across `thread_index_in_simdgroup` and fold with `simd_sum`. |
| `CONTIGUOUS_COPY_OVERHEAD` | `strided_slowdown` above 1.5. | `ensure_row_contiguous=True` copies strided and transposed inputs before the kernel runs. | Set `ensure_row_contiguous=False` and index with `x_strides`. |
| `FAST_MATH_NAN` | Gate 4 fails only when `math_mode` is `relaxed` or `fast`. | The compiler assumes no NaN or infinity and deletes the code that handles them. | Stay on `safe`, or sanitize inputs in MLX before the kernel. |

The CLI raises the first three and the fifth. You assign `SCALAR_SERIAL_LOOP` by reading the kernel source and `FAST_MATH_NAN` from the gate report.

## UNDER_OCCUPIED_GRID

Before: one 32-thread threadgroup per row. At N=1 that is one threadgroup. After: one threadgroup per tile of the row, with the partial sums added by a normal MLX op.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

BEFORE = """
    uint row = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    uint D = x_shape[1];
    T acc = 0;
    for (uint j = lane; j < D; j += 32) {
        T v = x[row * D + j];
        acc += v * v;
    }
    acc = simd_sum(acc);
    if (lane == 0) out[row] = acc;
"""
AFTER = """
    uint tile = threadgroup_position_in_grid.x;   // one tile of one row
    uint row = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    uint D = x_shape[1];
    uint lo = tile * tile_len;
    uint hi = min(lo + tile_len, D);
    T acc = 0;
    for (uint j = lo + lane; j < hi; j += 32) {
        T v = x[row * D + j];
        acc += v * v;
    }
    acc = simd_sum(acc);
    if (lane == 0) out[row * n_tiles + tile] = acc;
"""
k_before = mx.fast.metal_kernel(name="sumsq_lanes", input_names=["x"], output_names=["out"], source=BEFORE)
k_after = mx.fast.metal_kernel(name="sumsq_tiles", input_names=["x", "tile_len", "n_tiles"],
                               output_names=["out"], source=AFTER)

def before(x):
    n = x.shape[0]
    return k_before(inputs=[x], template=[("T", x.dtype)], grid=(n * 32, 1, 1), threadgroup=(32, 1, 1),
                    output_shapes=[(n,)], output_dtypes=[x.dtype])[0]

def after(x, tile_len=8192):
    n, d = x.shape
    n_tiles = (d + tile_len - 1) // tile_len
    partial = k_after(inputs=[x, mx.array(tile_len, dtype=mx.uint32), mx.array(n_tiles, dtype=mx.uint32)],
                      template=[("T", x.dtype)], grid=(n_tiles * 32, n, 1), threadgroup=(32, 1, 1),
                      output_shapes=[(n, n_tiles)], output_dtypes=[x.dtype])[0]
    return partial.sum(axis=1)

for shape in ((1, 1 << 18), (3, 100003)):
    x = mx.random.normal(shape).astype(mx.float32)
    with gpu_benchmark_lock():
        a, b = before(x), after(x)
        mx.eval(a, b)
    ref = (x * x).sum(axis=1)
    assert mx.allclose(a, ref, rtol=1e-3, atol=1e-2) and mx.allclose(b, ref, rtol=1e-3, atol=1e-2)
```

Pick `tile_len` so the smallest workload still launches at least `gpu_cores` threadgroups. Report the new grid in `candidate_dispatch`, or the profiler will compute occupancy for the old one.

Confirmed by: `occupancy.total_threadgroups` rises from 1 to 512 on a `(1, 4194304)` input, `waves` goes from 0.03125 to 16, and the tag disappears. Measured latency fell from 47,380 us to 63.8 us cold. The MLX expression `(x * x).sum(axis=1)` took 214.3 us cold on the same input, so the tiled kernel is 3.4x faster than the baseline.

## SLC_CACHE_MIRAGE

This tag describes the benchmark, and the kernel stays as it is. The "before" timing reuses one buffer. The "after" timing walks a ring of distinct buffers larger than `hardware.cold_ring_bytes`.

```python
import statistics
import time

import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

SOURCE = """
    uint lane = thread_index_in_simdgroup;
    uint lo = threadgroup_position_in_grid.x * 8192;
    T acc = 0;
    for (uint j = lo + lane; j < lo + 8192; j += 32) acc += x[j] * x[j];
    acc = simd_sum(acc);
    if (lane == 0) out[threadgroup_position_in_grid.x] = acc;
"""
kernel = mx.fast.metal_kernel(name="sumsq_flat", input_names=["x"], output_names=["out"], source=SOURCE)

def sumsq(x):  # x.size must be a multiple of 8192
    tiles = x.size // 8192
    return kernel(inputs=[x], template=[("T", x.dtype)], grid=(tiles * 32, 1, 1), threadgroup=(32, 1, 1),
                  output_shapes=[(tiles,)], output_dtypes=[x.dtype])[0].sum()

def median_us(fn, arg_sets, iters=10, inner=32, warmup_s=0.05):
    deadline = time.perf_counter() + warmup_s
    i = 0
    while time.perf_counter() < deadline:  # compile, then keep the GPU busy so clocks ramp up
        mx.eval(fn(*arg_sets[i % len(arg_sets)]))
        i += 1
    samples = []
    for i in range(iters):
        batch = [arg_sets[(i * inner + k) % len(arg_sets)] for k in range(inner)]
        t0 = time.perf_counter_ns()
        mx.eval([fn(*a) for a in batch])
        mx.synchronize()
        samples.append((time.perf_counter_ns() - t0) / 1e3 / inner)
    return statistics.median(samples)

x = mx.random.normal((1 << 22,)).astype(mx.float32)  # 16 MiB, smaller than the SLC
mx.eval(x)
assert mx.allclose(sumsq(x), (x * x).sum(), rtol=1e-3)

before_sets = [(x,)] * 64  # BEFORE: one buffer listed 64 times, still SLC-resident
ring_bytes = 160 * 2**20   # AFTER: use cold_ring_bytes from `mlx-kda hardware --json`
copies = ring_bytes // x.nbytes + 1
after_sets = [(x + mx.zeros((), dtype=x.dtype),) for _ in range(copies)]  # distinct buffers
mx.eval([s[0] for s in after_sets])

warm, cold = [], []
with gpu_benchmark_lock():
    for _ in range(3):  # alternate the two, keep the best round of each
        warm.append(median_us(sumsq, before_sets))
        cold.append(median_us(sumsq, after_sets))
for label, us in (("warm", min(warm)), ("cold", min(cold))):
    print(f"{label}: {us:.1f} us, {x.nbytes / us / 1e3:.0f} GB/s")
```

Confirmed by: the cold figure sits under the DRAM peak and `ring_copies x input_bytes` is at least `cold_ring_bytes`. Measured with the `vec<T, 4>` tiled kernel from chapter 03 on a 16 MiB input: 31.0 us warm, which would be 541 GB/s on a 410 GB/s chip, against 64.2 us cold (261 GB/s, 64% of peak). On a 64 MiB input warm and cold agreed (217.8 and 205.5 us), because that input cannot stay in a 36 MB cache. The scalar kernel above, run as written later in the same session, gave 48.7 us warm and 66.9 us cold.

Once you have the cold number, a memory-bound kernel only gets faster by moving fewer bytes. Fuse neighboring passes, keep intermediates in registers, and avoid hidden copies.

## REGISTER_PRESSURE_CAPPED

Before: each thread computes 64 output columns of a matrix product and keeps 64 accumulators live. After: one simdgroup holds an 8x8 output tile in a `simdgroup_matrix`, two values per thread.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

BEFORE = """
    uint j0 = thread_position_in_grid.x * 64;
    uint i = thread_position_in_grid.y;
    uint K = a_shape[1];
    uint N = b_shape[1];
    T acc[64];
    for (uint c = 0; c < 64; ++c) acc[c] = 0;
    for (uint k = 0; k < K; ++k) {
        T av = a[i * K + k];
        for (uint c = 0; c < 64; ++c) acc[c] += av * b[k * N + j0 + c];
    }
    for (uint c = 0; c < 64; ++c) out[i * N + j0 + c] = acc[c];
"""
AFTER = """
    uint tj = threadgroup_position_in_grid.x;   // 8-column tile of C
    uint ti = threadgroup_position_in_grid.y;   // 8-row tile of C
    uint K = a_shape[1];
    uint N = b_shape[1];
    simdgroup_matrix<T, 8, 8> acc = make_filled_simdgroup_matrix<T, 8, 8>(T(0));
    simdgroup_matrix<T, 8, 8> ma;
    simdgroup_matrix<T, 8, 8> mb;
    for (uint k = 0; k < K; k += 8) {
        simdgroup_load(ma, a + ti * 8 * K + k, K);
        simdgroup_load(mb, b + k * N + tj * 8, N);
        simdgroup_multiply_accumulate(acc, ma, mb, acc);
    }
    simdgroup_store(acc, out + ti * 8 * N + tj * 8, N);
"""
k_before = mx.fast.metal_kernel(name="mm_strip64", input_names=["a", "b"], output_names=["out"], source=BEFORE)
k_after = mx.fast.metal_kernel(name="mm_tiles", input_names=["a", "b"], output_names=["out"], source=AFTER)

def before(a, b):  # N must be a multiple of 64
    m, n = a.shape[0], b.shape[1]
    return k_before(inputs=[a, b], template=[("T", a.dtype)], grid=(n // 64, m, 1),
                    threadgroup=(min(32, n // 64), 8, 1), output_shapes=[(m, n)], output_dtypes=[a.dtype])[0]

def after(a, b):  # M, K and N must be multiples of 8
    m, k, n = a.shape[0], a.shape[1], b.shape[1]
    assert m % 8 == 0 and k % 8 == 0 and n % 8 == 0
    return k_after(inputs=[a, b], template=[("T", a.dtype)], grid=(n // 8 * 32, m // 8, 1),
                   threadgroup=(32, 1, 1), output_shapes=[(m, n)], output_dtypes=[a.dtype])[0]

a = mx.random.normal((64, 256)).astype(mx.float32)
b = mx.random.normal((256, 128)).astype(mx.float32)
with gpu_benchmark_lock():
    c0, c1 = before(a, b), after(a, b)
    mx.eval(c0, c1)
assert mx.allclose(c0, a @ b, rtol=1e-3, atol=1e-2) and mx.allclose(c1, a @ b, rtol=1e-3, atol=1e-2)
```

The tile kernel only covers shapes that are multiples of 8. Handle the remaining rows and columns with an explicit scalar edge kernel, and include a holdout shape that is not a multiple of 8.

Confirmed by: on a chip where the cap fired, `occupancy.max_total_threads_per_threadgroup` returns to 1024 and `register_pressure_capped` turns false. On the M4 Max the cap never fired (both kernels report 1024), so the confirmation there is latency: 204.4 us to 126.3 us on 512 x 512 x 512, and 103.2 us to 19.0 us on 64 x 1024 x 256.

## SCALAR_SERIAL_LOOP

Before: one thread per row walks the row. After: 32 lanes share the row and `simd_sum` folds them. The "after" kernel is the "before" kernel of `UNDER_OCCUPIED_GRID`, and the two fixes usually come as a pair.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

BEFORE = """
    uint row = thread_position_in_grid.x;
    uint D = x_shape[1];
    T acc = 0;
    for (uint j = 0; j < D; ++j) {   // every step waits for the previous add
        T v = x[row * D + j];
        acc += v * v;
    }
    out[row] = acc;
"""
AFTER = """
    uint row = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    uint D = x_shape[1];
    T acc = 0;
    for (uint j = lane; j < D; j += 32) {   // 32 independent chains, one per lane
        T v = x[row * D + j];
        acc += v * v;
    }
    acc = simd_sum(acc);
    if (lane == 0) out[row] = acc;
"""
k_before = mx.fast.metal_kernel(name="sumsq_serial", input_names=["x"], output_names=["out"], source=BEFORE)
k_after = mx.fast.metal_kernel(name="sumsq_lanes", input_names=["x"], output_names=["out"], source=AFTER)

x = mx.random.normal((4, 4099)).astype(mx.float32)
n = x.shape[0]
with gpu_benchmark_lock():
    a = k_before(inputs=[x], template=[("T", x.dtype)], grid=(n, 1, 1), threadgroup=(1, 1, 1),
                 output_shapes=[(n,)], output_dtypes=[x.dtype])[0]
    b = k_after(inputs=[x], template=[("T", x.dtype)], grid=(n * 32, 1, 1), threadgroup=(32, 1, 1),
                output_shapes=[(n,)], output_dtypes=[x.dtype])[0]
    mx.eval(a, b)
ref = (x * x).sum(axis=1)
assert mx.allclose(a, ref, rtol=1e-3) and mx.allclose(b, ref, rtol=1e-3)
```

Confirmed by: latency no longer scales with the row length on one thread. Measured on `(1, 4194304)`: 273,990 us to 47,380 us. On `(4, 1048576)`: 71,343 us to 2,556 us. The serial kernel also lost accuracy. Its float32 running sum over 4 million elements was off by 0.37% and failed `rtol=1e-3`, while the 32-lane version was within 0.003%.

After this fix the profiler still shows `UNDER_OCCUPIED_GRID` at decode shapes, because one row is one threadgroup. Apply the tile fix next.

## CONTIGUOUS_COPY_OVERHEAD

Before: the default kernel, which makes MLX copy a transposed input first. After: the same arithmetic with `ensure_row_contiguous=False`, reading through the strides MLX passes in.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

BEFORE = """
    uint col = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint W = x_shape[1];
    out[row * W + col] = x[row * W + col] * T(2);
"""
AFTER = """
    uint col = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint W = x_shape[1];
    out[row * W + col] = x[row * x_strides[0] + col * x_strides[1]] * T(2);
"""
k_before = mx.fast.metal_kernel(name="scale_default", input_names=["x"], output_names=["out"], source=BEFORE)
k_after = mx.fast.metal_kernel(name="scale_strided", input_names=["x"], output_names=["out"], source=AFTER,
                               ensure_row_contiguous=False)

def scale(kernel, x):
    return kernel(inputs=[x], template=[("T", x.dtype)], grid=(x.shape[1], x.shape[0], 1),
                  threadgroup=(32, 8, 1), output_shapes=[x.shape], output_dtypes=[x.dtype])[0]

m = mx.random.normal((512, 384)).astype(mx.float32)
wide = mx.random.normal((512, 768)).astype(mx.float32)
for view in (m, m.T, wide[:, ::2]):  # contiguous, transposed, sliced
    with gpu_benchmark_lock():
        a, b = scale(k_before, view), scale(k_after, view)
        mx.eval(a, b)
    assert mx.allclose(a, view * 2) and mx.allclose(b, view * 2)
```

MLX adds `x_shape`, `x_strides` and `x_ndim` to the generated signature when the body mentions them. Strides count elements. The output is always a fresh contiguous array, so index it with the logical row and column.

`elem_to_loc(i, x_shape, x_strides, x_ndim)` does the same job for any rank from a flat index. In the same test it took 467 to 530 us, about 5x the explicit version, because it divides once per dimension for every element. Prefer one grid axis per array dimension and explicit strides.

Confirmed by: `strided_slowdown` falls under 1.5 and gate 2 still passes. Measured on a 2048 x 2048 float32 input: the default kernel took 91.3 us contiguous and 237.8 us on the transposed view (2.60). The stride-aware kernel took 100.9 us and 99.4 us (0.99). On a `[:, ::2]` slice it went from 255.7 us to 161.4 us.

## FAST_MATH_NAN

Before: a kernel that replaces NaN with zero through a self-comparison, compiled with `math_mode` set to `fast`. After: the same body in the default `safe` mode.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

SOURCE = """
    uint i = thread_position_in_grid.x;
    T v = x[i];
    out[i] = (v == v) ? v : T(0);   // NaN is the only value that differs from itself
"""
x = mx.array([1.0, float("nan"), float("-inf"), 0.0, -2.5, 3.0, 8.0, float("nan")])
ref = mx.where(mx.isnan(x), 0.0, x)
results = {}
with gpu_benchmark_lock():
    for mode in ("fast", "safe"):  # BEFORE, then AFTER
        kernel = mx.fast.metal_kernel(name=f"nan_to_zero_{mode}", input_names=["x"], output_names=["out"],
                                      source=SOURCE, compile_options={"math_mode": mode})
        out = kernel(inputs=[x], template=[("T", x.dtype)], grid=(x.size, 1, 1), threadgroup=(x.size, 1, 1),
                     output_shapes=[x.shape], output_dtypes=[x.dtype])[0]
        mx.eval(out)
        results[mode] = out
assert mx.allclose(results["safe"], ref)  # -inf compares equal to -inf
print("fast leaks NaN:", bool(mx.isnan(results["fast"]).any()))
```

On the M4 Max, `fast` and `relaxed` both returned NaN for the NaN inputs. The compiler assumed `v == v` is always true and removed the branch. `safe` returned 0. In the same session `fast` also folded `v - v` and `v * 0` to 0 and `v / v` to 1, so infinities and NaNs stopped propagating the way the reference expects.

Some things held in every mode on that chip: `exp(-inf)` returned 0, a row softmax with `-inf` entries matched `mx.softmax` in float32 and float16, and a guard written with `metal::isnan` kept working. Do not rely on that list. It describes one chip and one compiler version, and gate 4 is the only test that counts.

Fast math does pay. A kernel with several `exp`, `tanh` and `log` calls ran 1.84x faster under `fast` (327.5 us to 177.7 us). If you want that speed, sanitize the inputs with MLX ops before the kernel, switch the mode, and keep it only if gate 4 passes.

Confirmed by: `mlx-kda verify --json` reports `summary.special_values` as `pass`, and the output matches the reference with `equal_nan=True`.

## Notes on the informational tags

`MEMORY_BANDWIDTH_BOUND` means the arithmetic intensity (`estimate_flops / estimate_bytes`) is under the ridge point, which is 35.9 FLOP per byte on a 32-core M4 Max. Most `mlx-lm` kernels land here. The fix is to move fewer bytes: fuse passes with `mx.compile` or inside the kernel, drop hidden copies, and use a narrower dtype where the task allows it. When cold `pct_dram_roofline` is above about 80, the kernel is done.

`COMPUTE_BOUND` means the intensity is above the ridge point. Check `pct_alu_roofline`. If it is low, look for idle lanes (`SCALAR_SERIAL_LOOP`), idle cores (`UNDER_OCCUPIED_GRID`) and scalar inner products that a `simdgroup_matrix` would run as one operation.

`DISPATCH_OVERHEAD_BOUND` means the latency is within 3x of `dispatch_floor_us`, the cost of a trivial MLX op (4.8 to 8.1 us in our runs). The kernel body is no longer the bottleneck. Fuse the kernel with its neighbors or do more work per launch.
