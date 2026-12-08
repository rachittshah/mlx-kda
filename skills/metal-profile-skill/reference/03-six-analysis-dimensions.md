# 03 The six analysis dimensions

Check these six things, in this order, on every profile. Each section says what the dimension measures, how to compute it from `mlx-kda profile --json` or by hand, which values mean trouble, and what it looked like on a real machine.

The worked examples were measured in one session on an M4 Max (32-core GPU, 410 GB/s, 14.7 TFLOP/s FP32), MLX 0.32.5. The machine was on battery with Low Power Mode on and shared its GPU with other jobs, so absolute latencies are slower than a plugged-in run. Each figure is the best median of 3 to 5 interleaved rounds. Use the ratios, and re-measure on your chip.

JSON paths below are relative to `workloads[i].impls.candidate`.

## Dimension 1: grid versus GPU core occupancy

What it measures: how many of the GPU cores receive work. One threadgroup runs on one core (chapter 02 shows the evidence), so a launch with fewer threadgroups than cores leaves cores idle.

How to compute it:

```python
import math

def occupancy(grid, threadgroup, gpu_cores):
    groups = math.prod(math.ceil(g / t) for g, t in zip(grid, threadgroup))
    waves = groups / gpu_cores
    tail_cores = groups % gpu_cores  # cores busy in the last, partial wave (0 means it is full)
    return groups, waves, tail_cores

assert occupancy((32, 1, 1), (32, 1, 1), 32) == (1, 0.03125, 1)       # decode, N=1
assert occupancy((16384, 1, 1), (32, 1, 1), 32) == (512, 16.0, 0)     # same row, tiled
assert occupancy((40 * 256, 1, 1), (256, 1, 1), 32) == (40, 1.25, 8)  # tail wave on 8 cores
```

The profiler reports the same numbers as `occupancy.total_threadgroups`, `occupancy.gpu_cores` and `occupancy.waves`. MLX `grid` is a thread count, so always divide by the threadgroup size first.

Thresholds:

- `waves` under 1.0 raises `UNDER_OCCUPIED_GRID`. Under 0.5 the CLI marks it critical.
- Between 1 and 2 waves, check the tail. 40 threadgroups on 32 cores is 1.25 waves: the second wave keeps 8 cores busy and 24 idle.
- Above a few waves the number stops being informative. Latency grows more slowly than the wave count.

Worked example: a row reduction at decode shape (N=1) maps one threadgroup of 32 threads to the row. That is 1 threadgroup on 1 of 32 cores, `waves` 0.03125. Measured on a 16 MiB row, this kernel took 47,380 us. Splitting the row into 512 tiles (16 waves) brought the same computation to 64 us cold. Chapter 04 has both kernels.

## Dimension 2: SLC-cold versus warm DRAM roofline

What it measures: how close the kernel gets to the memory bandwidth of the chip, and whether your timing read from DRAM at all.

How to compute it:

```python
def roofline(bytes_moved, flops, latency_us, peak_gbps, peak_tflops):
    gbps = bytes_moved / latency_us / 1e3  # bytes per us equals MB/s, so divide by 1e3 for GB/s
    intensity = flops / bytes_moved        # FLOP per byte
    ridge = peak_tflops * 1e3 / peak_gbps  # FLOP per byte where both limits meet
    return {
        "achieved_gbps": gbps,
        "pct_dram_roofline": 100 * gbps / peak_gbps,
        "arithmetic_intensity": intensity,
        "ridge_point": ridge,
        "bound": "memory" if intensity < ridge else "compute",
    }

n = 1 << 22  # one float32 row of 16 MiB, sum of squares: 1 multiply and 1 add per element
warm = roofline(4 * n, 2 * n, 31.0, 410.0, 14.7)
cold = roofline(4 * n, 2 * n, 64.2, 410.0, 14.7)
assert round(warm["pct_dram_roofline"]) == 132 and round(cold["pct_dram_roofline"]) == 64
assert round(warm["ridge_point"], 1) == 35.9 and warm["bound"] == "memory"
```

`bytes_moved` is `estimate_bytes(params)` from the task, and the latency is `cold.median_us`. The CLI reports the results under `cold_roofline` and `warm_roofline` with the field names used above. Count every byte the kernel must read and write once. If `estimate_bytes` is too generous, every percentage is inflated.

Thresholds:

- Warm `pct_dram_roofline` above 100: you measured the SLC. No kernel reads DRAM faster than the DRAM peak.
- `cold.median_us / warm.median_us` at or above 1.25: the CLI raises `SLC_CACHE_MIRAGE`. Report the cold number.
- Inputs smaller than `hardware.slc_bytes`: assume the warm number is flattering even if neither trigger fires.
- Cold `pct_dram_roofline` on a memory-bound kernel: under about 50 there is still headroom, so check dimensions 1, 4 and 6. Above about 80 the kernel is at the roofline, and only moving fewer bytes will help. These two cutoffs are rules of thumb.

Worked example, measured on the tiled sum of squares from chapter 04:

| Input | Warm (us) | Warm GB/s | Warm % of 410 | Cold (us) | Cold GB/s | Cold % of 410 | Cold / warm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 MiB | 31.0 | 541 | 132 | 64.2 | 261 | 64 | 2.07 |
| 64 MiB | 217.8 | 308 | 75 | 205.5 | 327 | 80 | 0.94 |

The 16 MiB input fits in the estimated 36 MB SLC. Warm, the kernel appears to move 541 GB/s on a chip whose DRAM peaks at 410. Cold, it moves 261 GB/s. A benchmark that reused one input would have reported a 2x faster kernel than a model will ever see. The 64 MiB input cannot fit in the SLC, and its warm and cold figures agree within noise.

The cold ring on this chip is `max(160 MiB, 3 x 36 MiB)`, so 160 MiB (`hardware.cold_ring_bytes` is 167772160). For the 16 MiB input the harness built 11 distinct copies.

## Dimension 3: simdgroup shuffle versus threadgroup barrier

What it measures: the cost of combining values across threads. Inside one simdgroup, `simd_sum`, `simd_max`, `simd_shuffle_down` and their relatives move values between the 32 lanes in registers. Across simdgroups you need threadgroup memory and `threadgroup_barrier`, and every barrier stops every thread in the threadgroup until all of them arrive.

How to compute it: count barriers per threadgroup from the source.

```text
tree reduction over TG threads:   log2(TG) + 1 barriers, TG slots of threadgroup memory
simd_sum, then one barrier:       1 barrier, TG / 32 slots
simd_sum with TG = 32:            0 barriers, no threadgroup memory
```

From the JSON, `occupancy.simdgroups_per_threadgroup` above 1 together with a non-zero `pipeline.static_threadgroup_memory_length` tells you the kernel pays for barriers. The three variants below compute the same 256-element group sums.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

TREE = """
    threadgroup T scratch[256];
    uint g = threadgroup_position_in_grid.x;
    uint lid = thread_index_in_threadgroup;
    scratch[lid] = x[g * 256 + lid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128; s > 0; s >>= 1) {
        if (lid < s) scratch[lid] += scratch[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) out[g] = scratch[0];
"""
SIMD_ONE_BARRIER = """
    threadgroup T partial[8];
    uint g = threadgroup_position_in_grid.x;
    uint lid = thread_index_in_threadgroup;
    T v = simd_sum(x[g * 256 + lid]);
    if (thread_index_in_simdgroup == 0) partial[simdgroup_index_in_threadgroup] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        T total = 0;
        for (uint s = 0; s < 8; ++s) total += partial[s];
        out[g] = total;
    }
"""
SIMD_NO_BARRIER = """
    uint g = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    T acc = 0;
    for (uint k = 0; k < 8; ++k) acc += x[g * 256 + k * 32 + lane];
    acc = simd_sum(acc);
    if (lane == 0) out[g] = acc;
"""

def run(source, name, x, threads_per_element, group):
    kernel = mx.fast.metal_kernel(name=name, input_names=["x"], output_names=["out"], source=source)
    return kernel(inputs=[x], template=[("T", mx.float32)],
                  grid=(x.size // threads_per_element, 1, 1), threadgroup=(group, 1, 1),
                  output_shapes=[(x.size // 256,)], output_dtypes=[x.dtype])[0]

x = mx.random.normal((1 << 16,)).astype(mx.float32)
ref = x.reshape(-1, 256).sum(axis=1)
with gpu_benchmark_lock():
    outs = [run(TREE, "sum_tree", x, 1, 256), run(SIMD_ONE_BARRIER, "sum_simd1", x, 1, 256),
            run(SIMD_NO_BARRIER, "sum_simd0", x, 8, 32)]
    mx.eval(outs)
for out in outs:
    assert mx.allclose(out, ref, rtol=1e-4, atol=1e-3)
```

Thresholds:

- More than one barrier per threadgroup in a reduction: replace the tree with `simd_sum` and a single barrier.
- A threadgroup larger than 32 threads whose only shared work is a reduction: try 32 threads and no barrier.

Worked example, measured over 4,194,304 float32 values (16,384 threadgroups in the first two rows):

| Variant | Barriers per threadgroup | Latency (us) | Speedup |
| --- | --- | --- | --- |
| Tree in threadgroup memory, 256 threads | 9 | 331.5 | 1.00 |
| `simd_sum`, one barrier, 256 threads | 1 | 149.5 | 2.22 |
| `simd_sum`, no barrier, 32 threads | 0 | 41.8 | 7.9 |

A rough cost per barrier from the first two rows: `(331.5 - 149.5) us x 32 cores / (16384 threadgroups x 8 barriers)` is about 44 ns of core time, including the threadgroup memory traffic that goes with each tree level.

## Dimension 4: coalesced vec<T, 4> memory transactions

What it measures: how many load and store instructions the kernel issues per byte. A scalar `float` load moves 4 bytes. A `vec<T, 4>` load moves 16 bytes for `float` and 8 for `half` in one transaction.

How to compute it: count loads in the hot loop. Loads per launch equal elements divided by elements per load, so `vec<T, 4>` loads cut the count by 4.

Cast through `packed_vec<T, 4>`. A packed vector has the alignment of `T`, so the load stays valid when an MLX view starts at an arbitrary element. Handle the last `D % 4` elements with a scalar loop. A vector load at the tail reads past the row, and gate 3 (canary) will catch it.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

VEC4 = """
    uint tile = threadgroup_position_in_grid.x;
    uint row = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    uint D = x_shape[1];
    uint lo = tile * tile_len;
    uint hi = min(lo + tile_len, D);
    uint hi4 = lo + ((hi - lo) / 4) * 4;
    vec<T, 4> acc4 = 0;
    for (uint j = lo + 4 * lane; j < hi4; j += 128) {   // 32 lanes x 4 elements per step
        vec<T, 4> v = *reinterpret_cast<const device packed_vec<T, 4>*>(x + row * D + j);
        acc4 += v * v;
    }
    T acc = acc4.x + acc4.y + acc4.z + acc4.w;
    for (uint j = hi4 + lane; j < hi; j += 32) {        // scalar tail, at most 3 elements
        T v = x[row * D + j];
        acc += v * v;
    }
    acc = simd_sum(acc);
    if (lane == 0) out[row * n_tiles + tile] = acc;
"""
kernel = mx.fast.metal_kernel(name="sumsq_vec4", input_names=["x", "tile_len", "n_tiles"],
                              output_names=["out"], source=VEC4)

def sumsq_vec4(x, tile_len=8192):
    n, d = x.shape
    n_tiles = (d + tile_len - 1) // tile_len
    partial = kernel(inputs=[x, mx.array(tile_len, dtype=mx.uint32), mx.array(n_tiles, dtype=mx.uint32)],
                     template=[("T", x.dtype)], grid=(n_tiles * 32, n, 1), threadgroup=(32, 1, 1),
                     output_shapes=[(n, n_tiles)], output_dtypes=[x.dtype])[0]
    return partial.sum(axis=1)

for shape in ((1, 1 << 20), (3, 100003)):  # the second shape exercises both tails
    x = mx.random.normal(shape).astype(mx.float32)
    with gpu_benchmark_lock():
        out = sumsq_vec4(x)
        mx.eval(out)
    assert mx.allclose(out, (x * x).sum(axis=1), rtol=1e-3, atol=1e-2)
```

Thresholds: there is no fixed number. Expect a gain when the data is cache-resident and loads dominate the loop. Expect nothing when the cold run is already limited by DRAM.

Worked example, measured against the same kernel with scalar loads:

| Case | Scalar loads (us) | `vec<T, 4>` loads (us) | Speedup |
| --- | --- | --- | --- |
| Tiled sum of squares, 4 MiB, warm | 28.3 | 20.3 | 1.39 |
| Tiled sum of squares, 16 MiB, warm | 39.0 | 31.0 | 1.26 |
| Tiled sum of squares, 16 MiB, cold | 63.8 | 64.2 | 0.99 |
| Elementwise `a * 0.5 + b`, 4M elements, cold | 152.0 | 156.2 | 0.97 |

Wide loads helped by 26% to 39% while the data sat in the SLC and by nothing once the kernel read from DRAM. Keep a `vec<T, 4>` change only if the cold number moves.

## Dimension 5: register pressure and simdgroup_matrix tiling

What it measures: how much state each thread keeps live, and what that does to the number of threads the GPU can run.

How to compute it:

```text
register_pressure_capped           = max_total_threads_per_threadgroup < 1024
threadgroup_exceeds_pipeline_limit = threads_per_threadgroup > max_total_threads_per_threadgroup
threads in flight                  = prod(grid)   (fat threads shrink this)
```

All three inputs are under `occupancy`. Chapter 02 has the sweep that finds where the limit drops on your chip.

Thresholds:

- `register_pressure_capped` true: the CLI raises `REGISTER_PRESSURE_CAPPED`. If `threadgroup_exceeds_pipeline_limit` is also true, the dispatch is invalid and the severity is critical.
- On M3 and later the limit may never move (it stayed at 1024 in every test on the M4 Max). There, check whether fat threads pushed the grid under one wave, and compare cold latency against a thin-thread version.

`simdgroup_matrix<T, 8, 8>` is the usual way out for matrix products. One simdgroup holds an 8x8 tile, 64 values across 32 lanes, so each thread carries two values per matrix and the multiply runs as one simdgroup operation.

Worked example: float32 matmul `C = A @ B` written five ways. "Strip" kernels keep that many accumulators per thread and compute that many output columns per thread.

| Kernel | 512 x 512 x 512 (us) | 64 x 1024 x 256 (us) |
| --- | --- | --- |
| 1 accumulator per thread | 421.3 | 51.0 |
| Strip of 8 | 423.9 | 55.4 |
| Strip of 32 | 325.3 | 31.6 |
| Strip of 64 | 204.4 | 103.2 |
| `simdgroup_matrix` 8x8 tiles | 126.3 | 19.0 |
| `mx.matmul` | 60.3 | 14.8 |

Every kernel reported `max_total_threads_per_threadgroup` 1024, so the pipeline limit says nothing here. Latency does. The strip of 64 was the fastest scalar kernel on the square shape, likely because each thread reuses its `A` loads 64 times. On the small shape it was the slowest. There it leaves 256 threads for the whole problem, 8 threadgroups of 32 threads on a 32-core GPU. The simdgroup tiles were fastest on both shapes and came within 1.3x to 2.1x of `mx.matmul`.

## Dimension 6: graph fusion and hidden copies

What it measures: work that MLX does around your kernel. Two things hide there. Elementwise ops that run as separate launches each make a full pass over memory. And a kernel built with the default `ensure_row_contiguous=True` makes MLX copy any strided or transposed input into a fresh buffer before the kernel starts.

How to compute fusion by hand: count the elementwise ops, then multiply by the array size. The tanh GELU below is 9 ops. Unfused, each op reads and writes at least one 16 MiB array, so at least 288 MiB move. `mx.compile` fuses them into one kernel that reads 16 MiB and writes 16 MiB.

How to compute the copy: `strided_slowdown` is the warm median on a strided view divided by the warm median on the contiguous input. The profiler reports it for the candidate, and gate 2 reports it under `details`. By hand, time the kernel on a contiguous input and on a transposed view:

```python
import statistics
import time

import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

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

def gelu(x):
    return 0.5 * x * (1 + mx.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))

SCALE = """
    uint col = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint W = x_shape[1];
    out[row * W + col] = x[row * W + col] * T(2);
"""
kernel = mx.fast.metal_kernel(name="scale_default", input_names=["x"], output_names=["out"], source=SCALE)

def scale(x):
    return kernel(inputs=[x], template=[("T", x.dtype)], grid=(x.shape[1], x.shape[0], 1),
                  threadgroup=(32, 8, 1), output_shapes=[x.shape], output_dtypes=[x.dtype])[0]

flat = mx.random.normal((1 << 22,)).astype(mx.float32)
m = mx.random.normal((2048, 2048)).astype(mx.float32)
view = m.T  # same buffer, swapped strides
fused = mx.compile(gelu)
mx.eval(flat, m)
assert mx.allclose(fused(flat), gelu(flat), atol=1e-5)
assert mx.allclose(scale(view), view * 2)
with gpu_benchmark_lock():
    fusion_gain = median_us(gelu, [(flat,)]) / median_us(fused, [(flat,)])
    strided_slowdown = median_us(scale, [(view,)]) / median_us(scale, [(m,)])
print(f"fusion gain {fusion_gain:.1f}x, strided_slowdown {strided_slowdown:.2f}")
```

Thresholds:

- `strided_slowdown` above 1.5 raises `CONTIGUOUS_COPY_OVERHEAD`.
- Any chain of three or more elementwise MLX ops next to the kernel is worth wrapping in `mx.compile`, or folding into the kernel body.

Worked example, measured:

| Case | Latency (us) | Ratio |
| --- | --- | --- |
| tanh GELU on 4M float32, op by op | 1023.3 | 1.00 |
| tanh GELU, `mx.compile` | 100.1 | 10.2x faster |
| Scale kernel, 2048 x 2048 contiguous input | 91.3 | 1.00 |
| Scale kernel, transposed view | 237.8 | 2.60x slower |
| Scale kernel, `[:, ::2]` slice | 255.7 | 2.80x slower |
| `mx.contiguous(m.T)` on its own | 97.8 | |

The 10.2x fusion gain is in line with the byte count: 9 passes against 1. The transposed view costs 2.6x, well over the 1.5 threshold, and `mx.contiguous` alone takes about as long as the kernel, which accounts for most of the gap. Chapter 04 shows the stride-aware kernel that removes the copy.
