# Simdgroup collectives and reductions

A simdgroup is 32 threads that execute in lockstep on every Apple GPU from M1 (G13) to M5 (G17). It plays the role of a CUDA warp. Metal exposes warp-level collectives as plain functions with no mask argument: `simd_sum`, `simd_max`, `simd_min`, `simd_prefix_exclusive_sum`, `simd_prefix_inclusive_sum`, `simd_shuffle`, `simd_shuffle_xor`, `simd_shuffle_down`, `simd_broadcast`.

Every example below accumulates in `float`, even for `half` and `bfloat16` inputs, and was checked against MLX on an M4 Max with MLX 0.32.5.

## Rules for collectives

- Keep all 32 lanes alive at the collective. The Metal spec defines simd functions over active threads. A lane that already returned is inactive, and a `simd_shuffle_xor` that reads from it returns undefined data. Mask out-of-range lanes with a neutral value (0 for sums, `-INFINITY` for max) instead of returning early.
- Every thread in the threadgroup must reach each `threadgroup_barrier`. An early `return` before a barrier is undefined behavior.
- Round the threadgroup size to a multiple of 32 so every simdgroup is full.
- When the grid is not a multiple of the threadgroup, the last threadgroup is partial. Derive a global simdgroup id from `thread_position_in_grid.x / 32`. A formula built from `threadgroup_position_in_grid` and `simdgroups_per_threadgroup` gave colliding ids in the partial threadgroup during testing.

## simd_sum, simd_max and prefix sums

One call reduces 32 lanes. `simd_prefix_exclusive_sum` gives each lane the sum of the lanes before it, which is the building block for stream compaction and segmented scans.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

src = """
uint i = thread_position_in_grid.x;
uint lane = thread_index_in_simdgroup;
uint sg = i / 32;                                // global simdgroup id
float v = (i < n) ? x[i] : 0.0f;                 // masked lanes add 0
float m = (i < n) ? x[i] : -INFINITY;            // masked lanes never win a max
float total = simd_sum(v);
float big = simd_max(m);
float before = simd_prefix_exclusive_sum(v);
if (i < n) prefix[i] = before;
if (lane == 0) { sums[sg] = total; maxes[sg] = big; }
"""
k = mx.fast.metal_kernel(name="simd_basics", input_names=["x", "n"],
                         output_names=["sums", "maxes", "prefix"], source=src)
with gpu_benchmark_lock():
    n = 90                                         # 3 simdgroups, the last one partial
    x = mx.random.normal((n,))
    grid = (n + 31) // 32 * 32
    sums, maxes, prefix = k(inputs=[x, n], grid=(grid, 1, 1), threadgroup=(64, 1, 1),
                            output_shapes=[(3,), (3,), (n,)], output_dtypes=[mx.float32] * 3)
    xp = mx.concatenate([x, mx.zeros(grid - n)]).reshape(3, 32)
    xm = mx.concatenate([x, mx.full((grid - n,), -mx.inf)]).reshape(3, 32)
    assert mx.allclose(sums, xp.sum(1), atol=1e-5)
    assert mx.array_equal(maxes, xm.max(1))
    excl = (mx.cumsum(xp, axis=1) - xp).reshape(-1)[:n]
    assert mx.allclose(prefix, excl, atol=1e-5)
```

## Butterfly all-reduce with simd_shuffle_xor

`simd_shuffle_xor(v, mask)` returns `v` from lane `lane ^ mask`. Five steps with masks 16, 8, 4, 2, 1 leave the full result in every lane. This is the direct port of the CUDA `__shfl_xor_sync` butterfly. Use it when you need a custom combine, such as the `(max, sum)` pair of an online softmax. For a plain sum or max, `simd_sum` and `simd_max` are shorter.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

header = """
inline float2 combine_max_sum(float2 a, float2 b) {
  // a, b = (running max, sum of exp(x - max)). -inf max means "empty".
  float m = max(a.x, b.x);
  float sa = (a.x == -INFINITY) ? 0.0f : a.y * metal::exp(a.x - m);
  float sb = (b.x == -INFINITY) ? 0.0f : b.y * metal::exp(b.x - m);
  return float2(m, sa + sb);
}
"""
src = """
uint i = thread_position_in_grid.x;
float v = x[i];
float2 ms = float2(v, v == -INFINITY ? 0.0f : 1.0f);
for (ushort mask = 16; mask > 0; mask >>= 1) {
  float2 other = float2(simd_shuffle_xor(ms.x, mask), simd_shuffle_xor(ms.y, mask));
  ms = combine_max_sum(ms, other);
}
out[i] = ms.y * metal::exp(ms.x);   // every lane holds sum(exp(x)) of its simdgroup
"""
k = mx.fast.metal_kernel(name="butterfly", input_names=["x"], output_names=["out"],
                         source=src, header=header)
with gpu_benchmark_lock():
    x = mx.random.normal((4, 32))
    x = mx.where(mx.random.uniform(shape=x.shape) < 0.3, -mx.inf, x)
    out = k(inputs=[x], grid=(128, 1, 1), threadgroup=(128, 1, 1),
            output_shapes=[(4, 32)], output_dtypes=[mx.float32])[0]
    ref = mx.broadcast_to(mx.exp(x).sum(1, keepdims=True), (4, 32))
    assert mx.allclose(out, ref, rtol=1e-5)
```

## Two-level threadgroup reduction

A threadgroup holds up to 1024 threads, which is 32 simdgroups. Reduce in two steps: each simdgroup reduces with `simd_sum`, lane 0 writes the partial into `threadgroup float partial[32]`, then simdgroup 0 reduces the partials. This needs one barrier and 128 bytes of threadgroup memory.

The kernel below sums each row of a `[rows, D]` array with one threadgroup per row. It works for any `D`, including sizes below 32 and sizes that are not a multiple of the threadgroup.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

src = """
threadgroup float partial[32];
uint row = threadgroup_position_in_grid.x;
uint tid = thread_index_in_threadgroup;
uint nt = threads_per_threadgroup.x;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
auto xr = x + size_t(row) * D;     // auto: tiny inputs arrive as constant T*

float acc = 0.0f;
for (uint j = tid; j < uint(D); j += nt) acc += float(xr[j]);
acc = simd_sum(acc);
if (lane == 0) partial[sg] = acc;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
  float v = (lane < simdgroups_per_threadgroup) ? partial[lane] : 0.0f;
  v = simd_sum(v);
  if (lane == 0) out[row] = v;
}
"""
row_sum_kernel = mx.fast.metal_kernel(name="row_sum", input_names=["x", "D"],
                                      output_names=["out"], source=src)

def row_sum(x, tg=256):
    rows, D = x.shape
    return row_sum_kernel(inputs=[x, D], template=[("T", x.dtype)],
                          grid=(rows * tg, 1, 1), threadgroup=(tg, 1, 1),
                          output_shapes=[(rows,)], output_dtypes=[mx.float32])[0]

with gpu_benchmark_lock():
    for dt in (mx.float32, mx.float16, mx.bfloat16):
        for D in (1, 31, 4096, 4100):
            x = mx.random.normal((6, D)).astype(dt)
            ref = x.astype(mx.float32).sum(-1)
            for tg in (32, 256, 1024):
                assert mx.allclose(row_sum(x, tg), ref, rtol=1e-4, atol=1e-3), (dt, D, tg)
```

## Row softmax with an online max and sum

One threadgroup handles one row. Each thread walks its strided slice once and keeps a running `(m, s)` pair: `m` is the max seen so far and `s` is the sum of `exp(x - m)`. When `m` grows, rescale `s` by `exp(m_old - m_new)`. The simdgroup and threadgroup combines merge pairs the same way.

Masked positions hold `-inf`. Two cases need explicit handling in float32:

1. A thread whose slice is all `-inf` has `m = -inf`. Computing `exp(m - M)` with `M = -inf` gives `exp(NaN)`. Test `m == -INFINITY` and use 0.
2. A fully masked row has `S = 0`. This kernel writes zeros for that row. `mx.softmax` returns NaN there, so the reference below masks those rows to 0. Pick one convention and match the model you are porting.

Write the guards as comparisons against `-INFINITY` and keep the default `math_mode="safe"`. Artifact 05 shows a NaN guard that `"fast"` silently deletes.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

src = """
threadgroup float part_m[32];
threadgroup float part_s[32];
uint row = threadgroup_position_in_grid.x;
uint tid = thread_index_in_threadgroup;
uint nt = threads_per_threadgroup.x;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint nsg = simdgroups_per_threadgroup;
auto xr = x + size_t(row) * D;     // auto: tiny inputs arrive as constant T*
auto yr = out + size_t(row) * D;

// 1. Per-thread online max and sum.
float m = -INFINITY, s = 0.0f;
for (uint j = tid; j < uint(D); j += nt) {
  float v = float(xr[j]);
  if (v == -INFINITY) continue;
  float m_new = max(m, v);
  s = s * metal::exp(m - m_new) + metal::exp(v - m_new);   // exp(-inf) == 0 in safe mode
  m = m_new;
}
// 2. Simdgroup combine.
float M = simd_max(m);
s = simd_sum((m == -INFINITY) ? 0.0f : s * metal::exp(m - M));
if (lane == 0) { part_m[sg] = M; part_s[sg] = s; }
threadgroup_barrier(mem_flags::mem_threadgroup);
// 3. Threadgroup combine: every thread reads the nsg partials.
float Mg = -INFINITY;
for (uint k = 0; k < nsg; ++k) Mg = max(Mg, part_m[k]);
float Sg = 0.0f;
for (uint k = 0; k < nsg; ++k)
  Sg += (part_m[k] == -INFINITY) ? 0.0f : part_s[k] * metal::exp(part_m[k] - Mg);
float inv = (Sg > 0.0f) ? 1.0f / Sg : 0.0f;   // fully masked row writes zeros
// 4. Normalize.
for (uint j = tid; j < uint(D); j += nt) {
  float v = float(xr[j]);
  yr[j] = T((v == -INFINITY) ? 0.0f : metal::exp(v - Mg) * inv);
}
"""
softmax_kernel = mx.fast.metal_kernel(name="online_softmax", input_names=["x", "D"],
                                      output_names=["out"], source=src)

def softmax_rows(x, tg=256):
    rows, D = x.shape
    return softmax_kernel(inputs=[x, D], template=[("T", x.dtype)],
                          grid=(rows * tg, 1, 1), threadgroup=(tg, 1, 1),
                          output_shapes=[x.shape], output_dtypes=[x.dtype])[0]

with gpu_benchmark_lock():
    for dt, tol in ((mx.float32, 1e-5), (mx.float16, 2e-3), (mx.bfloat16, 1e-2)):
        for D in (7, 128, 1000, 4100):
            x = mx.random.normal((5, D)) * 4
            keep = mx.random.uniform(shape=(5, D)) < mx.array([[1.0], [0.5], [0.02], [0.0], [1.0]])
            x = mx.where(keep, x, -mx.inf).astype(dt)
            ref = mx.softmax(x.astype(mx.float32), axis=-1)
            ref = mx.where(mx.isnan(ref), 0.0, ref)          # fully masked row -> 0
            for tg in (32, 1024):
                y = softmax_rows(x, tg).astype(mx.float32)
                assert not mx.isnan(y).any().item()
                assert mx.allclose(y, ref, atol=tol), (dt, D, tg)
```

## RMSNorm

RMSNorm is the same two-level reduction with a broadcast at the end. After simdgroup 0 finishes, it writes the scale into threadgroup memory, and a second barrier makes it visible to all threads.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

src = """
threadgroup float partial[32];
threadgroup float row_scale;
uint row = threadgroup_position_in_grid.x;
uint tid = thread_index_in_threadgroup;
uint nt = threads_per_threadgroup.x;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
auto xr = x + size_t(row) * D;     // auto: tiny inputs arrive as constant T*
auto yr = out + size_t(row) * D;

float acc = 0.0f;
for (uint j = tid; j < uint(D); j += nt) { float v = float(xr[j]); acc += v * v; }
acc = simd_sum(acc);
if (lane == 0) partial[sg] = acc;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
  float v = (lane < simdgroups_per_threadgroup) ? partial[lane] : 0.0f;
  v = simd_sum(v);
  if (lane == 0) row_scale = metal::precise::rsqrt(v / float(D) + eps);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float r = row_scale;
for (uint j = tid; j < uint(D); j += nt) yr[j] = T(float(xr[j]) * r * float(w[j]));
"""
rms_kernel = mx.fast.metal_kernel(name="rms_norm_wiki", input_names=["x", "w", "D", "eps"],
                                  output_names=["out"], source=src)

def rms_norm(x, w, eps=1e-5, tg=256):
    rows, D = x.shape
    return rms_kernel(inputs=[x, w, D, eps], template=[("T", x.dtype)],
                      grid=(rows * tg, 1, 1), threadgroup=(tg, 1, 1),
                      output_shapes=[x.shape], output_dtypes=[x.dtype])[0]

with gpu_benchmark_lock():
    for dt, tol in ((mx.float32, 1e-5), (mx.float16, 5e-3), (mx.bfloat16, 3e-2)):
        for D in (64, 4096, 4100):
            x = mx.random.normal((8, D)).astype(dt)
            w = (1 + 0.1 * mx.random.normal((D,))).astype(dt)
            ref = mx.fast.rms_norm(x.astype(mx.float32), w.astype(mx.float32), 1e-5)
            y = rms_norm(x, w).astype(mx.float32)
            assert mx.allclose(y, ref, atol=tol, rtol=tol), (dt, D)
```

## Choosing a threadgroup size

- Rows of 1024 or more elements: 256 to 1024 threads per row, one row per threadgroup.
- Short rows (under about 256 elements): one simdgroup per row and several rows per threadgroup, so the GPU still sees enough threads. A grid of 8 rows times 32 threads leaves most of a 32-core M4 Max idle (`UNDER_OCCUPIED_GRID`).
- A large threadgroup can fail to launch if the compiled kernel uses many registers, since the pipeline's `maxTotalThreadsPerThreadgroup` then drops below 1024. Measure it per chip with `introspect_pipeline` before you hardcode 1024.
