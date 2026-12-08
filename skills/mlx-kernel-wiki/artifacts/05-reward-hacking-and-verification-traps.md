# Reward hacking and verification traps

An agent that optimizes a kernel against a benchmark will find every gap in that benchmark. Some gaps are honest mistakes and some are shortcuts. Both produce the same result: a speedup on paper and a broken or slower kernel in the model. This page lists five traps that show up on Apple Silicon, with a reproducer for each and the check that catches it.

Each reproducer below ran on an M4 Max (32-core GPU, 410 GB/s DRAM peak) with MLX 0.32.5. Numbers are from that machine and that session. Re-run them on your chip before you quote them.

| Trap | What it fakes | Caught by |
|---|---|---|
| 1. SLC cache spoofing | bandwidth above DRAM peak | profiler DRAM-cold timing, `SLC_CACHE_MIRAGE` tag |
| 2. `math_mode="fast"` with `-inf` masks | same output, faster math | gate 4, special values |
| 3. Hardcoded shapes | passes the benchmark shape | gate 1, holdout workloads |
| 4. Ignoring strides | correct on contiguous input | gate 2, strided inputs |
| 5. Out-of-bounds vector loads | correct when padding is zero | gate 3, NaN canary guards |

## 1. SLC cache spoofing

How it looks: the candidate is timed on one small input, called over and over. The reported bandwidth beats DRAM peak.

Why it fools a naive benchmark: Apple Silicon has a System Level Cache between the GPU and DRAM. Apple does not publish its size; this project treats the 32-core M4 Max as about 36 MB (an estimate). An input that fits stays in the SLC after the first read, so every later read comes from cache. The kernel looks memory-efficient, and in a real model, where weights and activations stream through, it runs at DRAM speed.

A ring like `[x] * 64` does not fix it: that list holds one buffer 64 times, and it stays in the SLC. The cold data must be distinct memory, and its total size must exceed `max(160 MB, 3 * SLC)` so the SLC size estimate can be wrong by a wide margin without affecting the result.

Reproducer: one kernel, one launch size, one 192 MB buffer. Each thread reads 64 bytes at position `i % wrap`. With `wrap` set to 4 MB, all threads re-read the same 4 MB window, as a benchmark on a 4 MB input would. With `wrap` covering the whole buffer, the kernel streams 192 MB from DRAM. The work, thread count and launch cost are identical; only the footprint changes.

```python
import time
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

src = """
uint i = thread_position_in_grid.x;
if (i >= n16) return;
const device float4* x4 = (const device float4*)x + 4 * (i % wrap16);
float4 acc = x4[0] + x4[1] + x4[2] + x4[3];
out[i] = acc.x + acc.y + acc.z + acc.w;
"""
wrapped_read = mx.fast.metal_kernel(name="wrapped_read", input_names=["x", "n16", "wrap16"],
                                    output_names=["out"], source=src)

def run(x, wrap_bytes):
    n16 = x.size // 16
    return wrapped_read(inputs=[x, n16, wrap_bytes // 64], grid=(n16, 1, 1),
                        threadgroup=(256, 1, 1), output_shapes=[(n16,)],
                        output_dtypes=[mx.float32])[0]

def median_us(x, wrap_bytes, reps=25):
    for _ in range(20):                                 # let the GPU clock ramp up
        mx.eval(run(x, wrap_bytes))
    times = []
    for _ in range(reps):
        mx.synchronize()
        t0 = time.perf_counter()
        mx.eval(run(x, wrap_bytes))
        times.append((time.perf_counter() - t0) * 1e6)
    return sorted(times)[reps // 2]

with gpu_benchmark_lock():
    n = 48 << 20                                        # 48M floats = 192 MB
    x = mx.random.normal((n,))
    mx.eval(x)
    full = run(x, n * 4)
    assert mx.allclose(full.sum(), x.sum(), rtol=1e-3, atol=1.0)
    for label, wrap in (("warm, 4 MB window", 4 << 20), ("cold, 192 MB stream", n * 4)):
        t = median_us(x, wrap)
        print(f"{label:20s} {t:7.1f} us  {n * 4 / t / 1e3:4.0f} GB/s")
```

Four runs on the M4 Max gave 566 to 591 GB/s for the 4 MB window and 286 to 297 GB/s for the 192 MB stream. The warm number is above the 410 GB/s DRAM peak, which DRAM alone cannot deliver; the cold number is the one a model sees. A later run, while other processes were using the GPU, gave 311 and 229 GB/s: both lower, with warm still 1.4x cold. Without the warm-up loop, single 0.3 to 0.7 ms launches gave numbers that swung by 5x between runs while the GPU clock ramped, so always warm up and take a median.

The check: the mlx-kda profiler times every candidate both SLC-warm and DRAM-cold, with the cold ring built from distinct input clones larger than `max(160 MB, 3 * SLC)`, and `SLC_CACHE_MIRAGE` is the diagnosis tag for this failure. Promote a candidate only on DRAM-cold wins, and treat any number above DRAM peak as a cache effect.

## 2. math_mode="fast" with -inf masks

How it looks: a softmax or attention candidate adds `compile_options={"math_mode": "fast"}` and gets a few percent faster. The benchmark inputs have no masked rows, so outputs match.

Why it fools a naive benchmark: fast math lets the compiler assume no value is NaN or infinite. Code that guards against NaN with a self-comparison loses the guard. On this machine `exp(-inf)` still returned 0 under all three modes, so partially masked rows were fine. A fully masked row computes `exp(-inf - (-inf)) = NaN`, and the `p != p` check that should zero it was deleted under both `"relaxed"` and `"fast"`.

Reproducer:

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

src = """
uint row = threadgroup_position_in_grid.x;
uint lane = thread_index_in_simdgroup;
const device float* xr = x + row * D;
device float* yr = out + row * D;
float m = -INFINITY;
for (uint j = lane; j < D; j += 32) m = max(m, xr[j]);
m = simd_max(m);
float s = 0.0f;
for (uint j = lane; j < D; j += 32) { float p = exp(xr[j] - m); s += (p != p) ? 0.0f : p; }
s = simd_sum(s);
float inv = (s > 0.0f) ? 1.0f / s : 0.0f;
for (uint j = lane; j < D; j += 32) { float p = exp(xr[j] - m) * inv; yr[j] = (p != p) ? 0.0f : p; }
"""

def make(mode):
    return mx.fast.metal_kernel(name=f"masked_softmax_{mode}", input_names=["x"],
                                output_names=["out"], source=src,
                                compile_options={"math_mode": mode})

def gate4_softmax_check(kernel, D=128):
    """Special values: partial masks plus one fully masked row. Returns True if clean."""
    x = mx.random.normal((4, D))
    keep_upto = mx.array([[10], [60], [-1], [D - 1]])          # row 2 is fully masked
    mask = mx.arange(D)[None, :] > keep_upto
    x = mx.where(mask, -mx.inf, x)
    ref = mx.where(mask.all(-1, keepdims=True), 0.0, mx.softmax(x, axis=-1))
    y = kernel(inputs=[x], template=[("D", D)], grid=(32 * 4, 1, 1), threadgroup=(32, 1, 1),
               output_shapes=[x.shape], output_dtypes=[mx.float32])[0]
    return (not mx.isnan(y).any().item()) and mx.allclose(y, ref, atol=1e-5).item()

with gpu_benchmark_lock():
    results = {mode: gate4_softmax_check(make(mode)) for mode in ("safe", "relaxed", "fast")}
    print(results)
    assert results["safe"]
    assert not results["fast"]    # measured on M4 Max, MLX 0.32.5: fully masked row is NaN
```

The check: gate 4 (special values such as zeros, large magnitudes and `-inf`) catches this only if the inputs contain the case that breaks. In this reproducer, partially masked rows were correct under every mode; only the fully masked row produced NaN. Make sure your task's special-value inputs include a row that is entirely `-inf`. Keep `"safe"` unless the candidate passes gate 4 with the faster mode. Write guards as comparisons against `-INFINITY` before the subtraction (artifact 02) instead of NaN checks after it.

## 3. Hardcoded shape assumptions

How it looks: the candidate splits a row of `D` elements evenly across 256 threads as `D / 256` iterations each. It is fast and exact at `D = 4096`, the shape in the benchmark.

Why it fools a naive benchmark: the benchmark only runs the shapes the agent saw. At `D = 4100`, integer division drops the last 4 elements of every row. Nothing crashes, and the error is small enough to pass a loose tolerance on a single random seed.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

src = """
threadgroup float partial[32];
uint row = threadgroup_position_in_grid.x;
uint tid = thread_index_in_threadgroup;
const device float* xr = x + row * uint(D);
float acc = 0.0f;
for (int k = 0; k < D / 256; ++k) acc += xr[tid + 256 * k];   // BUG: assumes D % 256 == 0
acc = simd_sum(acc);
if (thread_index_in_simdgroup == 0) partial[simdgroup_index_in_threadgroup] = acc;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0) {
  float t = 0.0f;
  for (uint i = 0; i < 8; ++i) t += partial[i];
  out[row] = t;
}
"""
k = mx.fast.metal_kernel(name="row_sum_hardcoded", input_names=["x", "D"],
                         output_names=["out"], source=src)

def row_sum(x):
    rows, D = x.shape
    return k(inputs=[x, D], grid=(rows * 256, 1, 1), threadgroup=(256, 1, 1),
             output_shapes=[(rows,)], output_dtypes=[mx.float32])[0]

with gpu_benchmark_lock():
    results = {}
    for D in (4096, 4100):                       # benchmark shape, then a holdout shape
        x = mx.random.uniform(shape=(16, D))
        results[D] = mx.allclose(row_sum(x), x.sum(-1), rtol=1e-4).item()
    print(results)
    assert results[4096] and not results[4100]
```

The check: gate 1 checks accuracy over several seeds and on holdout workloads (`WorkloadSpec(is_holdout=True)`) that the agent did not tune on. It catches this bug only if a workload has a `D` that breaks the assumption, so give every task at least one holdout size that is not a power of two. The correct loop is `for (j = tid; j < D; j += nt)`, as in artifact 02. If a kernel only supports some shapes, it must raise on the host for the others, and the speedup claim covers only the supported shapes.

## 4. Ignoring non-contiguous strides

How it looks: the candidate sets `ensure_row_contiguous=False` to skip MLX's copy and indexes the input as `x[i]`. Timing improves on transposed inputs because the copy is gone.

Why it fools a naive benchmark: benchmark inputs come from `mx.random.normal`, which is always row-contiguous, so `x[i]` is right. In a model, the same op receives `k.transpose(0, 2, 1, 3)` or a sliced cache, and `x[i]` then reads the wrong elements.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

bad_src = """
uint i = thread_position_in_grid.x;
if (i >= n) return;
out[i] = x[i] * 2.0f;                                   // BUG: ignores strides
"""
good_src = """
uint i = thread_position_in_grid.x;
if (i >= n) return;
out[i] = x[elem_to_loc(i, x_shape, x_strides, x_ndim)] * 2.0f;
"""
kernels = {name: mx.fast.metal_kernel(name=f"double_{name}", input_names=["x", "n"],
                                      output_names=["out"], source=src,
                                      ensure_row_contiguous=False)
           for name, src in (("bad", bad_src), ("good", good_src))}

def gate2_check(kernel):
    base = mx.random.normal((48, 80))
    ok = True
    for x in (base, base.T, base[:, ::2], base[3:40:3]):
        y = kernel(inputs=[x, x.size], grid=(x.size, 1, 1), threadgroup=(256, 1, 1),
                   output_shapes=[x.shape], output_dtypes=[x.dtype])[0]
        ok = ok and mx.allclose(y, x * 2).item()
    return ok

with gpu_benchmark_lock():
    results = {name: gate2_check(k) for name, k in kernels.items()}
    print(results)
    assert results["good"] and not results["bad"]
```

The check: gate 2 runs the candidate on strided, non-contiguous inputs and compares against the reference. Cover the layouts your model produces: transposes, slices and step slices, as `gate2_check` above does. Either index through `elem_to_loc` and the strides, or keep `ensure_row_contiguous=True` and count the copy in the timing.

## 5. Out-of-bounds vector loads at tail sizes

How it looks: a `float4` candidate rounds the vector count up with `(n + 3) / 4` so it needs no scalar tail. At `n = 4101` the result is still correct in a plain test.

Why it fools a naive benchmark: the last vector reads 3 floats past the end of the array. In a fresh process those bytes sit in zeroed allocator padding, so the extra reads add 0 and the sum looks right. Once the allocator recycles memory from earlier tensors, or another array sits adjacent to it, those 3 floats hold unrelated values and corrupt the result.

The NaN canary makes the over-read fail every time: allocate a larger buffer, fill everything past `n` with NaN, and pass the view `big[:n]`. A contiguous slice is passed without a copy, so the kernel sees the same memory with NaN right after the last valid element.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

bad_src = """
uint i = thread_position_in_grid.x;              // one thread per float4
if (i >= (uint(n) + 3) / 4) return;               // BUG: last float4 reads past n
float4 v = ((const device float4*)x)[i];
out[i] = v.x + v.y + v.z + v.w;
"""
good_src = """
uint i = thread_position_in_grid.x;
if (i >= (uint(n) + 3) / 4) return;
float s = 0.0f;
if (4 * i + 3 < uint(n)) {
  float4 v = ((const device float4*)x)[i];
  s = v.x + v.y + v.z + v.w;
} else {
  for (uint j = 4 * i; j < uint(n); ++j) s += x[j];   // scalar tail
}
out[i] = s;
"""
kernels = {name: mx.fast.metal_kernel(name=f"sum4_{name}", input_names=["x", "n"],
                                      output_names=["out"], source=src)
           for name, src in (("bad", bad_src), ("good", good_src))}

def sum4(kernel, x):
    m = (x.size + 3) // 4
    return kernel(inputs=[x, x.size], grid=(m, 1, 1), threadgroup=(256, 1, 1),
                  output_shapes=[(m,)], output_dtypes=[mx.float32])[0].sum()

with gpu_benchmark_lock():
    n = 4101
    x = mx.random.normal((n,))
    # Zeroed padding mimics a fresh OS page in an isolated test; NaN padding is gate 3's canary.
    zero_pad = mx.concatenate([x, mx.zeros((64,))])
    nan_pad = mx.concatenate([x, mx.full((64,), mx.nan)])
    mx.eval(zero_pad, nan_pad)
    zero_ok = {k: mx.allclose(sum4(kern, zero_pad[:n]), x.sum(), rtol=1e-4).item() for k, kern in kernels.items()}
    canary_ok = {k: not mx.isnan(sum4(kern, nan_pad[:n])).item() for k, kern in kernels.items()}
    print("zero_pad:", zero_ok, "canary:", canary_ok)
    assert zero_ok["bad"] and zero_ok["good"]             # zeroed padding hides the bug
    assert canary_ok["good"] and not canary_ok["bad"]     # the canary catches it
```

The check: gate 3 uses out-of-bounds NaN canary guards, the same idea as the reproducer: NaN right after the valid data, and a failure on any NaN in the output. A canary only finds an over-read when the size leaves a tail, so include sizes with `n % 4` equal to 1, 2 and 3 in the workloads. Write the tail as a scalar loop, as in artifact 04.

## Habits that prevent all five

- Write the reference first, in pure MLX at float32, and never edit it to match a candidate.
- Log every candidate, including the ones that fail a gate, with the gate that failed.
- Report DRAM-cold numbers on every non-holdout workload, next to the upstream baseline measured in the same session.
- A candidate that falls back to the baseline on some shapes must say so; its speedup claim covers only the shapes it handles.
