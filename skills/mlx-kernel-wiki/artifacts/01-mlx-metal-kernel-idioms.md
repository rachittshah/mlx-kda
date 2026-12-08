# MLX metal_kernel idioms

This page covers how `mx.fast.metal_kernel` turns your body into a full Metal kernel, and the conventions you need to write one that runs on M1 to M5. Every snippet here was run on an M4 Max (32-core GPU, `applegpu_g16s`) with MLX 0.32.5 and checked against a pure MLX reference.

## What MLX generates

You write only the body of the kernel. MLX builds the signature from three sources:

1. `input_names`: each becomes a `const device T*` argument (or a `const constant T&` for Python scalars).
2. `output_names`: each becomes a `device T*` argument.
3. Metal attribute names that appear in your body text, such as `thread_position_in_grid`. MLX scans the source and adds only the attributes you mention.

Pass `verbose=True` to print the generated source. This call:

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

src = """
uint i = thread_position_in_grid.x;
if (i >= n) return;
out[i] = a[elem_to_loc(i, a_shape, a_strides, a_ndim)] * T(scale);
"""
k = mx.fast.metal_kernel(name="probe", input_names=["a", "n"], output_names=["out"],
                         source=src, ensure_row_contiguous=False)
with gpu_benchmark_lock():
    a = mx.arange(8, dtype=mx.float32)[::2]          # strided view: 0, 2, 4, 6
    out = k(inputs=[a, 4], template=[("T", mx.float32), ("scale", 3), ("flag", True)],
            grid=(4, 1, 1), threadgroup=(32, 1, 1),
            output_shapes=[(4,)], output_dtypes=[mx.float32], verbose=True)[0]
    assert mx.array_equal(out, a * 3)
```

printed this source (body and the long instantiation line trimmed):

```text
template <typename T, int scale, bool flag>
[[kernel]] void custom_kernel_probe_float_3_t_floatc_int32_ts_float(
  const constant float* a [[buffer(0)]],
  const constant int* a_shape [[buffer(1)]],
  const constant int64_t* a_strides [[buffer(2)]],
  const constant int& a_ndim [[buffer(3)]],
  const constant int32_t& n [[buffer(4)]],
  device float* out [[buffer(5)]],
  uint3 thread_position_in_grid [[thread_position_in_grid]]) {
...
}

template [[host_name("custom_kernel_probe_float_3_t_floatc_int32_ts_float")]] [[kernel]] decltype(...)
```

Facts you can read off this output:

- `a_shape` (`int*`), `a_strides` (`int64_t*`, in elements) and `a_ndim` (`int`) exist only because the body mentions them. MLX adds them per input, on demand.
- Outputs get no `_shape` argument. Writing `out_shape` fails to compile with "use of undeclared identifier". Pass output sizes as scalar inputs (`n` above).
- A Python `int` input becomes `const constant int32_t&`. A Python `float` becomes `const constant float&`.
- Template arguments become C++ template parameters and part of the kernel name. Every distinct combination compiles a new pipeline.
- The pointer for `a` says `constant` here because the array is small. On this build, inputs with fewer than 8 elements arrived as `const constant T*` and inputs with 8 or more as `const device T*`. Code that casts an input to `const device float4*` fails to compile for the tiny case. See artifact 04.

## Attribute names MLX detects

Use these exact names in the body. MLX declares each one with the type shown when it sees the name.

| Name | Type | CUDA analogue |
|---|---|---|
| `thread_position_in_grid` | `uint3` | `blockIdx * blockDim + threadIdx` |
| `thread_position_in_threadgroup` | `uint3` | `threadIdx` |
| `threadgroup_position_in_grid` | `uint3` | `blockIdx` |
| `threads_per_threadgroup` | `uint3` | `blockDim` |
| `threadgroups_per_grid` | `uint3` | `gridDim` |
| `grid_size` | `uint3` | `gridDim * blockDim` |
| `thread_index_in_threadgroup` | `uint` | flattened `threadIdx` |
| `simdgroup_index_in_threadgroup` | `uint` | `threadIdx.x / 32` |
| `thread_index_in_simdgroup` | `uint` | `threadIdx.x % 32` (lane id) |
| `simdgroups_per_threadgroup` | `uint` | `blockDim.x / 32` |
| `threads_per_simdgroup` | `uint` | `warpSize` (32 on every Apple GPU) |

## The grid counts threads

`grid=(gx, gy, gz)` is the total number of threads in each dimension, the same as Metal `dispatchThreads`. A CUDA port that passes the number of blocks launches far too few threads. MLX allows a grid that is not a multiple of the threadgroup; the last threadgroup is partial. This block counts how many threads actually ran:

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

src = """
uint i = thread_position_in_grid.x;
atomic_fetch_add_explicit(&count[0], 1, memory_order_relaxed);
"""
k = mx.fast.metal_kernel(name="count_threads", input_names=["dummy"], output_names=["count"],
                         source=src, atomic_outputs=True)
with gpu_benchmark_lock():
    count = k(inputs=[mx.zeros((8,))], grid=(1000, 1, 1), threadgroup=(256, 1, 1),
              output_shapes=[(1,)], output_dtypes=[mx.int32], init_value=0)[0]
    assert count.item() == 1000, count
```

You still need an out-of-range guard (`if (i >= n) return;`) whenever the grid is larger than the work. That happens when you round the grid up to a multiple of 32 so simdgroups are full, or when each thread handles several elements. If the body uses `simd_*` collectives or `threadgroup_barrier`, do not `return` early. Mask the value instead (contribute 0 or `-INFINITY`), as shown in artifact 02.

## Templates: types, integers and booleans

`template=[("T", mx.float16), ("N", 4), ("RELU", True)]` accepts dtypes, Python ints and Python bools. Use integer templates for anything the compiler should unroll, such as a head dimension or elements per thread.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

src = """
uint i = thread_position_in_grid.x * N;
for (int j = 0; j < N; ++j) {
  if (i + j < n) {
    float v = float(x[i + j]) * 2.0f;
    if (RELU) v = max(v, 0.0f);
    out[i + j] = T(v);
  }
}
"""
k = mx.fast.metal_kernel(name="scale_relu", input_names=["x", "n"], output_names=["out"], source=src)

def scale_relu(x, relu):
    n, N = x.size, 4
    return k(inputs=[x, n], template=[("T", x.dtype), ("N", N), ("RELU", relu)],
             grid=((n + N - 1) // N, 1, 1), threadgroup=(256, 1, 1),
             output_shapes=[x.shape], output_dtypes=[x.dtype])[0]

with gpu_benchmark_lock():
    for dt in (mx.float32, mx.float16, mx.bfloat16):
        x = mx.random.normal((1003,)).astype(dt)
        assert mx.allclose(scale_relu(x, True), mx.maximum(x * 2, 0), atol=1e-2)
        assert mx.allclose(scale_relu(x, False), x * 2, atol=1e-2)
```

Inside the body, `float(x[i])` works for `half` and MLX's `bfloat16_t`. Accumulate in `float` and cast back with `T(v)` on store.

## Helpers in header=

`header=` text goes before the generated kernel. Put `inline` helper functions, `constant` tables and `#include` lines there. The body cannot define functions.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

header = """
inline float gelu_tanh(float x) {
  const float c = 0.7978845608f;  // sqrt(2 / pi)
  return 0.5f * x * (1.0f + metal::precise::tanh(c * (x + 0.044715f * x * x * x)));
}
"""
src = """
uint i = thread_position_in_grid.x;
if (i >= n) return;
out[i] = T(gelu_tanh(float(x[i])));
"""
k = mx.fast.metal_kernel(name="gelu", input_names=["x", "n"], output_names=["out"],
                         source=src, header=header)
with gpu_benchmark_lock():
    x = mx.random.normal((4097,))
    out = k(inputs=[x, x.size], template=[("T", mx.float32)], grid=(x.size, 1, 1),
            threadgroup=(256, 1, 1), output_shapes=[x.shape], output_dtypes=[x.dtype])[0]
    ref = 0.5 * x * (1 + mx.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))
    assert mx.allclose(out, ref, atol=1e-5)
```

## ensure_row_contiguous and elem_to_loc

With the default `ensure_row_contiguous=True`, MLX copies any non-contiguous input (a transpose, a strided slice) into a fresh row-major buffer before the kernel runs. The copy is correct, and it is a full extra read and write that shows up in DRAM-cold timing as `CONTIGUOUS_COPY_OVERHEAD`.

Set it to `False` to skip the copy. Then you must index through the strides. `elem_to_loc(index, shape, strides, ndim)` is available in the body: it maps a row-major logical index to a memory offset.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

src = """
uint i = thread_position_in_grid.x;
if (i >= n) return;
out[i] = x[elem_to_loc(i, x_shape, x_strides, x_ndim)] + 1.0f;
"""
k = mx.fast.metal_kernel(name="add_one_strided", input_names=["x", "n"], output_names=["out"],
                         source=src, ensure_row_contiguous=False)
with gpu_benchmark_lock():
    base = mx.random.normal((64, 96))
    for x in (base, base.T, base[::2, 1::3], base.T[5:40]):
        out = k(inputs=[x, x.size], grid=(x.size, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[x.shape], output_dtypes=[x.dtype])[0]
        assert mx.allclose(out, x + 1), x.shape
```

For a 2D tile loop where you know the layout, read `x_strides[0]` and `x_strides[1]` directly and skip the per-element division inside `elem_to_loc`.

## Atomic outputs and init_value

`atomic_outputs=True` declares every output as `device atomic<T>*`. Use `atomic_fetch_add_explicit(&out[k], v, memory_order_relaxed)`. Both `float` and `int32` outputs worked in testing. Always pass `init_value=0`: without it the output buffer is uninitialized, and a histogram run without it on this machine came back with every bin off by about 0.006.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

src = """
uint i = thread_position_in_grid.x;
if (i >= n) return;
atomic_fetch_add_explicit(&hist[bins[i]], w[i], memory_order_relaxed);
"""
k = mx.fast.metal_kernel(name="weighted_hist", input_names=["bins", "w", "n"],
                         output_names=["hist"], source=src, atomic_outputs=True)
with gpu_benchmark_lock():
    n, nb = 100_000, 64
    bins = mx.random.randint(0, nb, (n,)).astype(mx.uint32)
    w = mx.random.uniform(shape=(n,))
    hist = k(inputs=[bins, w, n], grid=(n, 1, 1), threadgroup=(256, 1, 1),
             output_shapes=[(nb,)], output_dtypes=[mx.float32], init_value=0)[0]
    ref = mx.zeros((nb,)).at[bins].add(w)
    assert mx.allclose(hist, ref, rtol=1e-4)
```

Float atomic adds commit in a different order on every run, so the result is not bitwise deterministic. Summing 1M floats into one atomic counter ten times gave ten different results on this machine. Gate 5 (bitwise determinism) fails on that. Prefer a two-level reduction (artifact 02) when the output must be reproducible.

## compile_options and math_mode

`compile_options={"math_mode": "safe" | "relaxed" | "fast"}` sets the Metal math mode. The default `"safe"` keeps IEEE behavior. `"relaxed"` and `"fast"` let the compiler assume values are finite and reassociate arithmetic. On this M4 Max, `(v + 1e8f) - 1e8f` returned 0 under `"safe"` and `"relaxed"` and returned `v` under `"fast"`. A `p != p` NaN check was removed under both `"relaxed"` and `"fast"`. Artifact 05 shows the softmax bug this causes.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

src = "uint i = thread_position_in_grid.x; out[i] = (x[i] + 1e8f) - 1e8f;"
with gpu_benchmark_lock():
    x = mx.array([0.125, 1.5, 2.0, 3.25])
    res = {}
    for mode in ("safe", "fast"):
        k = mx.fast.metal_kernel(name=f"reassoc_{mode}", input_names=["x"], output_names=["out"],
                                 source=src, compile_options={"math_mode": mode})
        res[mode] = k(inputs=[x], grid=(4, 1, 1), threadgroup=(4, 1, 1),
                      output_shapes=[(4,)], output_dtypes=[mx.float32])[0]
    assert mx.array_equal(res["safe"], mx.zeros(4))   # IEEE: x is lost under 1e8
    assert mx.array_equal(res["fast"], x)             # compiler folded the add and subtract
```

## Build the kernel once, at module scope

`mx.fast.metal_kernel(...)` returns a callable. Create it once when the module loads, then call it many times. The first call compiles the Metal library: 63 ms for a one-line kernel on this machine. Later calls took 0.55 ms, even when the kernel object was re-created with the same name and source, because MLX caches the compiled library. Module scope keeps that cache hit cheap and obvious. Never build the source string from runtime shapes, since each new string is a new compile; pass shapes as scalar inputs or integer templates instead.

## Interaction with mx.compile and a CPU fallback

A kernel call composes with ordinary MLX ops and with `mx.compile`. A Python `int` scalar input is captured when `mx.compile` traces, and `mx.compile` retraces when input shapes change, so values taken from `x.shape` stay correct.

Custom Metal kernels run only on the GPU. Passing `stream=mx.cpu` raises `[metal_kernel] Only supports the GPU.`, and builds without Metal (Linux CPU or CUDA) cannot run them at all. Guard the call and fall back to plain MLX ops in both cases. The fallback is a correctness path; do not time it as the candidate.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

_SILU_SRC = """
uint i = thread_position_in_grid.x;
if (i >= n) return;
float v = float(x[i]);
out[i] = T(v / (1.0f + metal::exp(-v)));
"""
_silu_kernel = mx.fast.metal_kernel(name="silu", input_names=["x", "n"],
                                    output_names=["out"], source=_SILU_SRC)

def silu(x, stream=None):
    if not mx.metal.is_available() or (stream is not None and stream == mx.cpu):
        return x * mx.sigmoid(x)                     # CPU stream or non-Metal build
    return _silu_kernel(inputs=[x, x.size], template=[("T", x.dtype)],
                        grid=(x.size, 1, 1), threadgroup=(256, 1, 1),
                        output_shapes=[x.shape], output_dtypes=[x.dtype])[0]

def block(x, w):
    return silu(x @ w) + x

with gpu_benchmark_lock():
    compiled = mx.compile(block)
    for rows in (8, 24):                             # second shape forces a retrace
        x, w = mx.random.normal((rows, 64)), mx.random.normal((64, 64)) * 0.1
        ref = (x @ w) * mx.sigmoid(x @ w) + x
        assert mx.allclose(compiled(x, w), ref, atol=1e-5)
    x = mx.random.normal((100,))
    assert mx.allclose(silu(x, stream=mx.cpu), x * mx.sigmoid(x))
    try:
        _silu_kernel(inputs=[x, x.size], template=[("T", x.dtype)], grid=(100, 1, 1),
                     threadgroup=(100, 1, 1), output_shapes=[x.shape],
                     output_dtypes=[x.dtype], stream=mx.cpu)
        raise AssertionError("expected the CPU stream to be rejected")
    except ValueError as e:
        assert "Only supports the GPU" in str(e)
```
