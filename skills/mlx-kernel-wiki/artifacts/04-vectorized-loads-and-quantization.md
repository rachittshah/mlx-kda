# Vectorized loads and quantization

Memory-bound kernels move fewer, wider loads per thread when they read 16 bytes at a time. The Metal idiom is the same as `float4` loads in CUDA: reinterpret the device pointer as `vec<T, 4>` and read 16 bytes (float) or 8 bytes (half, bfloat) per load. This page covers the vector load, the alignment and tail traps around it, and the bit-packed int4 and int8 layouts used by `mx.quantize`.

Everything here ran on an M4 Max with MLX 0.32.5 and matched a pure MLX reference.

## Vector types

| MLX dtype | Body type `T` | 4-wide vector | Bytes per vector |
|---|---|---|---|
| `mx.float32` | `float` | `float4` or `vec<float, 4>` | 16 |
| `mx.float16` | `float16_t` (`half`) | `half4` or `vec<half, 4>` | 8 |
| `mx.bfloat16` | `bfloat16_t` | `bfloat4` or `vec<bfloat16_t, 4>` | 8 |

`vec<T, 4>` works for all three when `T` is a template parameter, so one body serves every dtype. Convert to `float4` with `float4(v)` before doing math.

## Three rules for vector loads

1. Address space. MLX declares tiny inputs (fewer than 8 elements on this build) as `const constant T*`. A cast to `const device vec<T, 4>*` then fails to compile with "cannot initialize ... with an rvalue of type 'const constant float *'". Route tiny inputs to a scalar kernel on the host.
2. Alignment. The MSL spec requires a `vec<T, 4>` access to be aligned to its size. MLX passes contiguous views with their element offset: `x[1:]` of a float32 array reached the kernel at an address that was 4 mod 16, even with `ensure_row_contiguous=True`, because a contiguous view needs no copy. The M4 Max returned correct values for those misaligned loads, and the spec does not promise that on other chips. Check `ulong(x) % sizeof(vec<T, 4>)` inside the kernel and take a scalar path when it is nonzero.
3. Tails. When `n` is not a multiple of 4, the last `n % 4` elements need scalar loads. Rounding the vector count up reads past the end of the buffer. Artifact 05 shows how that over-read hides in a plain test.

## Vector scale with alignment check and scalar tail

Thread `i < n / 4` handles one vector. One extra thread handles the tail. If the input or output pointer is misaligned, every thread falls back to four scalar loads. The branch takes the same direction for every thread in the grid, so it never splits a simdgroup.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

VEC_SRC = """
uint i = thread_position_in_grid.x;
uint n4 = uint(n) / 4;
bool aligned = (ulong(x) % sizeof(vec<T, 4>)) == 0 && (ulong(out) % sizeof(vec<T, 4>)) == 0;
if (i < n4) {
  if (aligned) {
    vec<T, 4> v = ((const device vec<T, 4>*)x)[i];
    ((device vec<T, 4>*)out)[i] = vec<T, 4>(float4(v) * s);
  } else {
    for (uint j = 4 * i; j < 4 * i + 4; ++j) out[j] = T(float(x[j]) * s);
  }
} else if (i == n4) {
  for (uint j = 4 * n4; j < uint(n); ++j) out[j] = T(float(x[j]) * s);   // 0 to 3 elements
}
"""
SCALAR_SRC = """
uint i = thread_position_in_grid.x;
if (i < uint(n)) out[i] = T(float(x[i]) * s);
"""
_vec = mx.fast.metal_kernel(name="scale_vec4", input_names=["x", "n", "s"],
                            output_names=["out"], source=VEC_SRC)
_scalar = mx.fast.metal_kernel(name="scale_scalar", input_names=["x", "n", "s"],
                               output_names=["out"], source=SCALAR_SRC)

def scale(x, s):
    n = x.size
    kernel, threads = (_scalar, n) if n < 8 else (_vec, n // 4 + 1)
    return kernel(inputs=[x, n, s], template=[("T", x.dtype)], grid=(threads, 1, 1),
                  threadgroup=(256, 1, 1), output_shapes=[x.shape], output_dtypes=[x.dtype])[0]

with gpu_benchmark_lock():
    for dt in (mx.float32, mx.float16, mx.bfloat16):
        big = mx.random.normal((5000,)).astype(dt)
        for n in (1, 5, 7, 8, 9, 10, 11, 4096, 4099):
            for off in (0, 1, 3):                      # off > 0 gives a misaligned view
                x = big[off:off + n]
                assert mx.allclose(scale(x, 1.5), x * 1.5, atol=1e-2), (dt, n, off)
```

For a bandwidth test, also try 8 elements per thread (two `vec<T, 4>` loads, or one `vec<half, 8>`-sized chunk as two `half4`). Measure DRAM-cold with the mlx-kda profiler. A warm input that fits in the SLC reads faster than DRAM (artifact 05, trap 1), which hides differences between load widths.

## int4 layout used by mx.quantize

`mx.quantize(w, group_size=64, bits=4)` on a `[N, K]` matrix returns:

- `w_q`: `uint32` of shape `[N, K / 8]`. Each word packs 8 consecutive values, element `e` in bits `4e` to `4e + 3`. Element 0 is in the low nibble.
- `scales` and `biases`: shape `[N, K / group_size]`, in the dtype of `w`.
- Dequantized value: `scale * q + bias`, with `q` in 0 to 15.

The same rule holds for 8-bit, with 4 values per word in 8-bit fields. Check `w_q.shape` and the pure MLX unpack below before you trust this layout on another MLX version.

## int4 dequantize kernel

One thread expands one `uint32` into 8 outputs. With `group_size = 64`, one word never straddles two groups because 64 is a multiple of 8.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

src = """
uint word = thread_position_in_grid.x;          // index into w_q, row-major [N, K/8]
uint row = thread_position_in_grid.y;
uint words_per_row = uint(K) / 8;
if (word >= words_per_row) return;
uint32_t packed = w_q[row * words_per_row + word];
uint g = (word * 8) / GROUP;
float sc = float(scales[row * (uint(K) / GROUP) + g]);
float bi = float(biases[row * (uint(K) / GROUP) + g]);
for (int e = 0; e < 8; ++e) {
  float q = float((packed >> (4 * e)) & 0xFu);
  out[row * uint(K) + word * 8 + e] = T(sc * q + bi);
}
"""
_deq4 = mx.fast.metal_kernel(name="dequant_int4", input_names=["w_q", "scales", "biases", "K"],
                             output_names=["out"], source=src)

def dequant_int4(w_q, scales, biases, group_size):
    N, words = w_q.shape
    K = words * 8
    return _deq4(inputs=[w_q, scales, biases, K],
                 template=[("T", scales.dtype), ("GROUP", group_size)],
                 grid=(words, N, 1), threadgroup=(64, 1, 1),
                 output_shapes=[(N, K)], output_dtypes=[scales.dtype])[0]

def unpack_int4_reference(w_q, scales, biases, group_size):
    shifts = mx.arange(0, 32, 4, dtype=mx.uint32)
    q = ((w_q[..., None] >> shifts) & 0xF).reshape(w_q.shape[0], -1).astype(mx.float32)
    s = mx.repeat(scales.astype(mx.float32), group_size, axis=1)
    b = mx.repeat(biases.astype(mx.float32), group_size, axis=1)
    return s * q + b

with gpu_benchmark_lock():
    for dt in (mx.float32, mx.float16, mx.bfloat16):
        for gs in (32, 64, 128):
            w = mx.random.normal((96, 512)).astype(dt)
            w_q, scales, biases = mx.quantize(w, group_size=gs, bits=4)
            out = dequant_int4(w_q, scales, biases, gs).astype(mx.float32)
            ref = unpack_int4_reference(w_q, scales, biases, gs)
            assert mx.allclose(out, ref, atol=1e-2, rtol=1e-2), (dt, gs)
            assert mx.allclose(out, mx.dequantize(w_q, scales, biases, gs, 4).astype(mx.float32),
                               atol=1e-2, rtol=1e-2)
```

## Fused int4 matrix-vector product

Dequantizing to memory and then calling a matmul moves the full-precision weights through DRAM. A fused kernel reads only the packed words. One simdgroup computes one output row: lanes stride over the row's words, each lane dequantizes 8 values into registers, multiplies by `x`, and `simd_sum` finishes the dot product.

The `x` reads use `vec<T, 4>` at offsets that are multiples of 8 elements, so they stay aligned whenever `x` starts aligned. A fresh MLX array starts aligned. A sliced `x` can arrive misaligned (rule 2 above), so either add the same `ulong(x)` check as the scale kernel or make the caller pass an unsliced vector.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

src = """
uint row = thread_position_in_grid.y;
uint lane = thread_index_in_simdgroup;
uint words_per_row = uint(K) / 8;
const device uint32_t* wr = w_q + row * words_per_row;
float acc = 0.0f;
for (uint word = lane; word < words_per_row; word += 32) {
  uint32_t packed = wr[word];
  uint g = (word * 8) / GROUP;
  float sc = float(scales[row * (uint(K) / GROUP) + g]);
  float bi = float(biases[row * (uint(K) / GROUP) + g]);
  float4 x0 = float4(((const device vec<T, 4>*)x)[2 * word]);
  float4 x1 = float4(((const device vec<T, 4>*)x)[2 * word + 1]);
  float4 q0 = float4(packed & 0xFu, (packed >> 4) & 0xFu, (packed >> 8) & 0xFu, (packed >> 12) & 0xFu);
  float4 q1 = float4((packed >> 16) & 0xFu, (packed >> 20) & 0xFu, (packed >> 24) & 0xFu, packed >> 28);
  // sum((sc*q + bi) * x) = sc * dot(q, x) + bi * sum(x)
  acc += sc * (dot(q0, x0) + dot(q1, x1)) + bi * (x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w);
}
acc = simd_sum(acc);
if (lane == 0) y[row] = T(acc);
"""
_qmv = mx.fast.metal_kernel(name="qmv_int4", input_names=["w_q", "scales", "biases", "x", "K"],
                            output_names=["y"], source=src)

def qmv_int4(w_q, scales, biases, x, group_size):
    N, words = w_q.shape
    return _qmv(inputs=[w_q, scales, biases, x, words * 8],
                template=[("T", x.dtype), ("GROUP", group_size)],
                grid=(32, N, 1), threadgroup=(32, 4, 1),
                output_shapes=[(N,)], output_dtypes=[x.dtype])[0]

with gpu_benchmark_lock():
    for dt, tol in ((mx.float32, 1e-3), (mx.float16, 5e-2)):
        N, K, gs = 256, 1024, 64
        w = mx.random.normal((N, K)).astype(dt)
        x = mx.random.normal((K,)).astype(dt)
        w_q, scales, biases = mx.quantize(w, group_size=gs, bits=4)
        y = qmv_int4(w_q, scales, biases, x, gs).astype(mx.float32)
        w_deq = mx.dequantize(w_q, scales, biases, gs, 4).astype(mx.float32)
        ref = w_deq @ x.astype(mx.float32)
        assert mx.allclose(y, ref, atol=tol, rtol=tol), dt
        ref_mlx = mx.quantized_matmul(x[None], w_q, scales, biases, transpose=True,
                                      group_size=gs, bits=4)[0].astype(mx.float32)
        assert mx.allclose(y, ref_mlx, atol=tol * 4, rtol=tol * 4), dt
```

The factored form `sc * dot(q, x) + bi * sum(x)` saves one multiply-add per element. MLX's own quantized kernels use the same idea: `load_vector` in `mlx/backend/metal/kernels/quantized.h` returns `sum(x)` for the bias term while it copies `x` into registers, and it pre-divides `x` by powers of two so masked bit fields can be multiplied without shifting them down first.

## int8 with as_type

For 8-bit, reinterpret the word as `uchar4` with `as_type`, then widen to `float4`. Element 0 is again in the low byte.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

src = """
uint word = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
uint words_per_row = uint(K) / 4;
if (word >= words_per_row) return;
uchar4 b = as_type<uchar4>(w_q[row * words_per_row + word]);
uint g = (word * 4) / GROUP;
float sc = float(scales[row * (uint(K) / GROUP) + g]);
float bi = float(biases[row * (uint(K) / GROUP) + g]);
float4 v = sc * float4(b) + bi;
((device vec<T, 4>*)out)[row * words_per_row + word] = vec<T, 4>(v);
"""
_deq8 = mx.fast.metal_kernel(name="dequant_int8", input_names=["w_q", "scales", "biases", "K"],
                             output_names=["out"], source=src)

with gpu_benchmark_lock():
    for dt in (mx.float32, mx.float16):
        gs = 64
        w = mx.random.normal((64, 256)).astype(dt)
        w_q, scales, biases = mx.quantize(w, group_size=gs, bits=8)
        N, words = w_q.shape
        out = _deq8(inputs=[w_q, scales, biases, words * 4], template=[("T", dt), ("GROUP", gs)],
                    grid=(words, N, 1), threadgroup=(64, 1, 1),
                    output_shapes=[(N, words * 4)], output_dtypes=[dt])[0]
        shifts = mx.arange(0, 32, 8, dtype=mx.uint32)
        q = ((w_q[..., None] >> shifts) & 0xFF).reshape(N, -1).astype(mx.float32)
        ref = mx.repeat(scales.astype(mx.float32), gs, 1) * q + mx.repeat(biases.astype(mx.float32), gs, 1)
        assert mx.allclose(out.astype(mx.float32), ref, atol=1e-2, rtol=1e-2), dt
```

The output store here is a `vec<T, 4>` write into a fresh MLX output buffer, which starts at offset 0 and is aligned. Only inputs can arrive as offset views.

## Checklist for quantized kernels

- Verify the bit order against a pure MLX unpack of `mx.quantize` output, as above, before you test speed.
- Test `group_size` 32, 64 and 128. A kernel that hardcodes 64 passes at 64 and fails silently elsewhere.
- Count bytes for the roofline as packed weights plus scales plus biases plus activations. Using the full-precision weight size makes a quantized kernel look several times faster than it is.
- Test a `K` that is not a multiple of 128 if your model has one, and reject unsupported `K` on the host with a clear error.
