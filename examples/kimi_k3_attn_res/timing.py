"""Shared GPU timing helpers for this example (SLC-warm and DRAM-cold).

Every measurement runs inside ``mlx_kda.lock.gpu_benchmark_lock`` so that
parallel workers never share the M4 Max GPU while a number is being taken.

* Warm: one input set reused for every call, so after the first call the
  working set sits in the 36 MB system level cache (SLC) when it fits.
* Cold: a ring of distinct input sets whose total size is at least 192 MB,
  walked in order, so each call reads inputs that were evicted from the SLC.
  The ring is capped at ``MAX_RING_SETS`` views; see the note below.

Each burst is capped at about 1.5 s of wall time. Implementations are timed
round-robin (A, B, C, A, B, C, ...) so slow drift in clocks or background load
hits every candidate equally. We report the minimum and the median over the
rounds as microseconds per call.
"""

from __future__ import annotations

import math
import statistics
import time
from typing import Callable, Sequence

import mlx.core as mx

from mlx_kda.lock import gpu_benchmark_lock

COLD_RING_BYTES = 192 * 1024 * 1024
# Metal caps the number of live buffers, so tiny inputs (a few KB per set) get
# a ring of at most this many sets. Those shapes are launch bound anyway.
MAX_RING_SETS = 16384
MAX_BURST_S = 1.5
TARGET_BURST_S = 0.1
LIVE_OUTPUT_BYTES = 128 * 1024 * 1024


def ring_size(bytes_per_set: int, cold: bool) -> int:
    if not cold:
        return 1
    return min(MAX_RING_SETS, max(2, math.ceil(COLD_RING_BYTES / max(1, bytes_per_set))))


def _burst(fn: Callable, sets: Sequence[tuple], iters: int, group: int) -> float:
    n_sets = len(sets)
    t0 = time.perf_counter()
    prev = None
    i = 0
    while i < iters:
        outs = []
        for _ in range(min(group, iters - i)):
            outs.append(fn(*sets[i % n_sets]))
            i += 1
        mx.async_eval(outs)
        prev = outs
    mx.eval(prev)
    return time.perf_counter() - t0


def time_many(
    fns: dict[str, Callable],
    sets: Sequence[tuple],
    out_bytes: int,
    rounds: int = 7,
    min_iters: int = 8,
) -> dict[str, tuple[float, float]]:
    """Return ``{name: (min_us, median_us)}`` per call for each implementation.

    All implementations in a comparison share one identical iteration count per
    burst and run in alternating order across rounds so sync amortization and
    clock drift affect every candidate equally.
    """
    group = max(1, min(256, LIVE_OUTPUT_BYTES // max(1, out_bytes)))
    samples: dict[str, list[float]] = {k: [] for k in fns}
    with gpu_benchmark_lock():
        pers: list[float] = []
        for fn in fns.values():
            _burst(fn, sets, max(len(sets), 2), group)  # compile + touch every set
            probe = max(min_iters, min(len(sets), 64))
            pers.append(_burst(fn, sets, probe, group) / probe)
        fastest = min(pers)
        slowest = max(pers)
        shared_n = max(min_iters, int(TARGET_BURST_S / max(fastest, 1e-7)))
        if len(sets) > 1:
            shared_n = max(shared_n, len(sets))  # cover the whole cold ring
        shared_n = min(shared_n, max(min_iters, int(MAX_BURST_S / max(slowest, 1e-7))))
        items = list(fns.items())
        for r in range(rounds):
            order = items if r % 2 == 0 else list(reversed(items))
            for name, fn in order:
                samples[name].append(_burst(fn, sets, shared_n, group) / shared_n)
    return {k: (min(v) * 1e6, statistics.median(v) * 1e6) for k, v in samples.items()}
