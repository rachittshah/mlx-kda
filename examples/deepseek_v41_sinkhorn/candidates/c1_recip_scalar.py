"""c1_recip_scalar: upstream layout, reciprocal multiply and float4 loads only.

This isolates the arithmetic change. The thread layout (one thread per
matrix), the ``float m[HC*HC]`` array, the single ``t`` loop and the run time
``rows ? :`` index select are all kept exactly as upstream. Two things change:

* each sum is followed by one ``1.0f / (s + e)`` and HC multiplies, where
  upstream does HC divisions,
* the matrix is loaded and stored as float4 (float32 input with HC*HC
  divisible by 4; other inputs are read element by element as upstream does).

MLX 0.32.5 compiles kernels in the "safe" math mode, so the ``1.0f / x`` here
is still a correctly rounded IEEE division.
"""

from __future__ import annotations

import mlx.core as mx

NAME = "c1_recip_scalar"

_VEC_LOAD = """
        for (int k = 0; k < HC * HC; k += 4) {
            float4 v = *(const device packed_float4*)(comb + n * HC * HC + k);
            m[k] = v.x; m[k + 1] = v.y; m[k + 2] = v.z; m[k + 3] = v.w;
        }"""
_VEC_STORE = """
        for (int k = 0; k < HC * HC; k += 4) {
            *(device packed_float4*)(out + n * HC * HC + k) =
                float4(m[k], m[k + 1], m[k + 2], m[k + 3]);
        }"""
_ELEM_LOAD = """
        for (int k = 0; k < HC * HC; k++) {
            m[k] = float(comb[n * HC * HC + k]);
        }"""
_ELEM_STORE = """
        for (int k = 0; k < HC * HC; k++) {
            out[n * HC * HC + k] = m[k];
        }"""


def _source(vec_io: bool) -> str:
    load, store = (_VEC_LOAD, _VEC_STORE) if vec_io else (_ELEM_LOAD, _ELEM_STORE)
    return f"""
        uint n = thread_position_in_grid.x;
        if (n >= uint(comb_shape[0])) {{
            return;
        }}
        float m[HC * HC];{load}
        float e = float(eps[0]);
        for (int t = 0; t < 2 * ITERS - 1; t++) {{
            bool rows = t % 2 == 1;
            for (int a = 0; a < HC; a++) {{
                float s = 0.0f;
                for (int b = 0; b < HC; b++) {{
                    s += rows ? m[a * HC + b] : m[b * HC + a];
                }}
                float inv = 1.0f / (s + e);
                for (int b = 0; b < HC; b++) {{
                    int k = rows ? a * HC + b : b * HC + a;
                    m[k] = m[k] * inv;
                }}
            }}
        }}{store}
    """


def _make(vec_io: bool):
    if not mx.metal.is_available():
        return None
    return mx.fast.metal_kernel(
        name=f"ds41_sinkhorn_c1_{'vec' if vec_io else 'elem'}",
        input_names=["comb", "eps"],
        output_names=["out"],
        source=_source(vec_io),
    )


_KERNEL_VEC = _make(True)
_KERNEL_ELEM = _make(False)
_HALF = (mx.float16, mx.bfloat16)


def sinkhorn(comb: mx.array, iters: int, eps: mx.array) -> mx.array:
    if _KERNEL_VEC is None or iters < 1 or comb.size == 0 or mx.default_device() != mx.gpu:
        # Upstream's non-Metal loop, with the float32 output of the kernel path.
        comb = comb.astype(mx.float32)
        comb = comb / (mx.sum(comb, axis=-2, keepdims=True) + eps)
        for _ in range(iters - 1):
            comb = comb / (mx.sum(comb, axis=-1, keepdims=True) + eps)
            comb = comb / (mx.sum(comb, axis=-2, keepdims=True) + eps)
        return comb
    shape = comb.shape
    hc = shape[-1]
    dt = comb.dtype
    f32 = dt == mx.float32
    if not f32 and dt not in _HALF:
        comb = comb.astype(mx.float32)
        f32 = True
    n = comb.size // (hc * hc)
    flat = comb.reshape(n, hc, hc)
    # MLX binds inputs with fewer than 8 elements in the constant address
    # space, where the device float4 cast does not compile; HC >= 4 is safe.
    vec = f32 and hc >= 4 and (hc * hc) % 4 == 0
    (out,) = (_KERNEL_VEC if vec else _KERNEL_ELEM)(
        inputs=[flat, eps],
        template=[("HC", hc), ("ITERS", iters)],
        grid=(n, 1, 1),
        threadgroup=(min(n, 256), 1, 1),
        output_shapes=[flat.shape],
        output_dtypes=[mx.float32],
    )
    return out.reshape(shape)
