"""c7_upstream_fastdiv: the upstream kernel with one token changed.

The Metal source is upstream's, character for character, except that
``m[k] = m[k] / d`` becomes ``m[k] = fast::divide(m[k], d)``. Layout, loads,
loop structure and the number of divisions are unchanged.

MLX 0.32.5 compiles custom kernels in the "safe" math mode, so upstream's
``/`` is a correctly rounded IEEE division. This candidate measures how much
of upstream's time is that division alone, with no other change. It is the
smallest possible upstream patch.
"""

from __future__ import annotations

import mlx.core as mx

NAME = "c7_upstream_fastdiv"

_SOURCE = """
        uint n = thread_position_in_grid.x;
        if (n >= comb_shape[0]) {
            return;
        }
        float m[HC * HC];
        for (int k = 0; k < HC * HC; k++) {
            m[k] = comb[n * HC * HC + k];
        }
        float e = eps[0];
        for (int t = 0; t < 2 * ITERS - 1; t++) {
            bool rows = t % 2 == 1;
            for (int a = 0; a < HC; a++) {
                float s = 0.0f;
                for (int b = 0; b < HC; b++) {
                    s += rows ? m[a * HC + b] : m[b * HC + a];
                }
                float d = s + e;
                for (int b = 0; b < HC; b++) {
                    int k = rows ? a * HC + b : b * HC + a;
                    m[k] = fast::divide(m[k], d);
                }
            }
        }
        for (int k = 0; k < HC * HC; k++) {
            out[n * HC * HC + k] = m[k];
        }
    """

_KERNEL = (
    mx.fast.metal_kernel(
        name="ds41_sinkhorn_c7_upstream_fastdiv",
        input_names=["comb", "eps"],
        output_names=["out"],
        source=_SOURCE,
    )
    if mx.metal.is_available()
    else None
)


def sinkhorn(comb: mx.array, iters: int, eps: mx.array) -> mx.array:
    if _KERNEL is None or iters < 1 or comb.size == 0 or mx.default_device() != mx.gpu:
        comb = comb.astype(mx.float32)
        comb = comb / (mx.sum(comb, axis=-2, keepdims=True) + eps)
        for _ in range(iters - 1):
            comb = comb / (mx.sum(comb, axis=-1, keepdims=True) + eps)
            comb = comb / (mx.sum(comb, axis=-2, keepdims=True) + eps)
        return comb
    hc = comb.shape[-1]
    flat = comb.reshape(-1, hc, hc)
    (out,) = _KERNEL(
        inputs=[flat, eps],
        template=[("HC", hc), ("ITERS", iters)],
        grid=(flat.shape[0], 1, 1),
        threadgroup=(min(flat.shape[0], 256), 1, 1),
        output_shapes=[flat.shape],
        output_dtypes=[mx.float32],
    )
    return out.reshape(comb.shape)
