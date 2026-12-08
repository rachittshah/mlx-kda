"""Stock upstream baseline and FP32 oracle for Kimi-K3 ``attn_res_combine``.

``upstream_kernels.py`` in this directory is a byte-for-byte copy of
``mlx_lm/models/kimi_k3/kernels.py`` from ``ml-explore/mlx-lm`` main
(commit 3c5fda5, fetched 2026-12-08). We import it untouched so the baseline
is exactly what ships upstream.

Shapes (as used by ``kimi_k3.ResidualBlocks``):

* ``raw``         ``[K, *batch, D]`` activations of the K earlier residual blocks (bf16/fp16)
* ``inv_rms``     ``[K, *batch]`` float32 inverse RMS of each block
* ``partial_sum`` ``[*batch, D]`` the running residual of the current block (bf16/fp16)
* ``w_eff``       ``[D]`` float32, norm weight times projection weight
* ``eps``         python float

The output is a softmax-weighted mix of the K blocks plus the partial sum, with
one softmax over K + 1 logits per token.
"""

from __future__ import annotations

import os
import sys

import mlx.core as mx

if __package__:
    from .upstream_kernels import (
        _ATTN_RES_SOURCE,
        _ATTN_RES_THREADS,
        _attn_res_combine_reference,
        _attn_res_kernel,
        attn_res_combine,
    )
else:  # loaded by file path: import siblings through the package name
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from kimi_k3_attn_res.upstream_kernels import (  # type: ignore[no-redef]
        _ATTN_RES_SOURCE,
        _ATTN_RES_THREADS,
        _attn_res_combine_reference,
        _attn_res_kernel,
        attn_res_combine,
    )

UPSTREAM_PATH = "mlx_lm/models/kimi_k3/kernels.py"
UPSTREAM_COMMIT = "3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca"

__all__ = [
    "UPSTREAM_COMMIT",
    "UPSTREAM_PATH",
    "_ATTN_RES_SOURCE",
    "_ATTN_RES_THREADS",
    "_attn_res_combine_reference",
    "_attn_res_kernel",
    "baseline_attn_res_combine",
    "reference_attn_res_combine",
]


def baseline_attn_res_combine(raw, inv_rms, partial_sum, w_eff, eps):
    """The stock upstream Metal kernel path, unchanged."""
    return attn_res_combine(raw, inv_rms, partial_sum, w_eff, eps, use_kernel=True)


def reference_attn_res_combine(raw, inv_rms, partial_sum, w_eff, eps):
    """Pure FP32 oracle. Every input is upcast and the result stays float32.

    This is the same math as the upstream reference, minus the final cast
    back to the activation dtype, evaluated on the CPU stream so it never
    shares code with any Metal kernel under test.
    """
    with mx.stream(mx.cpu):
        rf = raw.astype(mx.float32)
        pf = partial_sum.astype(mx.float32)
        wf = w_eff.astype(mx.float32)
        p_logit = (pf @ wf) * mx.rsqrt((pf * pf).mean(axis=-1) + eps)
        logits = mx.concatenate([(rf @ wf) * inv_rms.astype(mx.float32), p_logit[None]])
        p = mx.softmax(logits, axis=0, precise=True)
        out = (p[:-1, ..., None] * rf).sum(axis=0) + p[-1, ..., None] * pf
        mx.eval(out)
    return out
