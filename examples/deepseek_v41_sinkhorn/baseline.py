"""Stock upstream baseline and FP32 oracle for DeepSeek-V4.1 mHC ``sinkhorn``.

``upstream_kernels.py`` in this directory is a byte-for-byte copy of
``mlx_lm/models/deepseek_v41/kernels.py`` from ``ml-explore/mlx-lm`` main
(commit 3c5fda5, fetched 2026-12-08). We import it untouched so the baseline
is exactly what ships upstream.

``comb`` is ``[*batch, HC, HC]`` float32 (softmax over the last axis plus
``hc_eps`` in ``HyperConnection``). The routine normalizes the columns once,
then alternates rows and columns ``iters - 1`` more times, so it runs
``2 * iters - 1`` half steps in total.
"""

from __future__ import annotations

import os
import sys

import mlx.core as mx

if __package__:
    from .upstream_kernels import _sinkhorn_kernel, sinkhorn
else:  # loaded by file path: import siblings through the package name
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from deepseek_v41_sinkhorn.upstream_kernels import _sinkhorn_kernel, sinkhorn  # type: ignore[no-redef]

UPSTREAM_PATH = "mlx_lm/models/deepseek_v41/kernels.py"
UPSTREAM_COMMIT = "3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca"


def _upstream_source() -> str:
    """The MSL body upstream builds inside ``_make_sinkhorn_kernel`` (for profilers)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "upstream_kernels.py")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    start = text.index('source = """') + len('source = """')
    return text[start : text.index('"""', start)]


UPSTREAM_SOURCE = _upstream_source()

__all__ = [
    "UPSTREAM_COMMIT",
    "UPSTREAM_PATH",
    "UPSTREAM_SOURCE",
    "_sinkhorn_kernel",
    "baseline_sinkhorn",
    "reference_sinkhorn",
]


def baseline_sinkhorn(comb: mx.array, iters: int, eps: mx.array) -> mx.array:
    """The stock upstream Metal kernel path, unchanged."""
    return sinkhorn(comb, iters=iters, eps=eps)


def reference_sinkhorn(comb: mx.array, iters: int, eps: mx.array) -> mx.array:
    """Pure FP32 oracle: the upstream non-Metal loop, forced onto the CPU stream.

    It uses true IEEE division and the same half-step order as the model, so
    it shares no code with any Metal kernel under test.
    """
    with mx.stream(mx.cpu):
        c = comb.astype(mx.float32)
        e = eps.astype(mx.float32)
        c = c / (mx.sum(c, axis=-2, keepdims=True) + e)
        for _ in range(iters - 1):
            c = c / (mx.sum(c, axis=-1, keepdims=True) + e)
            c = c / (mx.sum(c, axis=-2, keepdims=True) + e)
        mx.eval(c)
    return c
