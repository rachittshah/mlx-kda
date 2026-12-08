"""Latency measurement (SLC-warm and DRAM-cold), roofline math and occupancy analysis.

Apple Silicon puts a large system level cache (SLC, 8-96 MB) between the GPU and
DRAM. Re-running a kernel on the same small inputs measures SLC bandwidth, which
can exceed the DRAM peak and makes kernels look faster than they are in a real
model. The cold path here cycles through a ring of distinct input clones whose
total size is at least `max(160 MB, 3 * SLC)`, so each dispatch reads inputs that
were evicted from the SLC by the dispatches before it.
"""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

from mlx_kda.contract import DispatchConfig
from mlx_kda.lock import gpu_benchmark_lock

# Never let the cold ring use more than this fraction of the GPU working set.
MAX_RING_FRACTION_OF_WORKING_SET = 0.25
MAX_RING_COPIES = 4096


@dataclass
class LatencyStats:
    """Per-dispatch wall latency in microseconds (submit -> results ready)."""

    median_us: float
    p95_us: float
    min_us: float
    mean_us: float
    n: int
    mode: str = "sync"
    inner: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mx():
    import mlx.core as mx

    return mx


def summarize(samples_us: Sequence[float]) -> LatencyStats:
    s = sorted(samples_us)
    if not s:
        return LatencyStats(float("nan"), float("nan"), float("nan"), float("nan"), 0)
    p95 = s[min(len(s) - 1, max(0, math.ceil(0.95 * len(s)) - 1))]
    return LatencyStats(
        median_us=float(statistics.median(s)),
        p95_us=float(p95),
        min_us=float(s[0]),
        mean_us=float(statistics.fmean(s)),
        n=len(s),
    )


def is_array(x: Any) -> bool:
    try:
        mx = _mx()
    except Exception:
        return False
    return isinstance(x, mx.array)


def input_nbytes(inputs: Sequence[Any]) -> int:
    return int(sum(x.nbytes for x in inputs if is_array(x)))


def clone_inputs(inputs: Sequence[Any]) -> tuple[Any, ...]:
    """Return copies of every mx.array input backed by fresh, distinct GPU buffers."""
    mx = _mx()
    out = tuple(mx.add(x, mx.zeros((), dtype=x.dtype)) if is_array(x) else x for x in inputs)
    mx.eval([x for x in out if is_array(x)])
    return out


def plan_cold_ring(per_set_bytes: int, ring_bytes: int, working_set_bytes: int | None = None) -> int:
    """Number of distinct input sets needed so the ring spans `ring_bytes`.

    At least 2 copies (so consecutive dispatches never share buffers), capped by
    `MAX_RING_COPIES` and by a quarter of the GPU working set.
    """
    if per_set_bytes <= 0:
        return 2
    copies = math.ceil(ring_bytes / per_set_bytes) + 1
    if working_set_bytes:
        cap = int(working_set_bytes * MAX_RING_FRACTION_OF_WORKING_SET) // per_set_bytes
        copies = min(copies, max(2, cap))
    return int(max(2, min(copies, MAX_RING_COPIES)))


def build_cold_ring(inputs: Sequence[Any], ring_bytes: int, working_set_bytes: int | None = None) -> list[tuple[Any, ...]]:
    n = plan_cold_ring(input_nbytes(inputs), ring_bytes, working_set_bytes)
    return [clone_inputs(inputs) for _ in range(n)]


PIPELINE_TARGET_US = 2000.0  # aim for ~2 ms of GPU work per pipelined sample
MAX_INNER = 64
WARMUP_MIN_US = 50000.0  # keep the GPU busy >= 50 ms before timing so clocks ramp up


def time_fn(
    fn: Callable[..., Any],
    input_sets: Sequence[Sequence[Any]],
    iters: int = 50,
    warmup: int = 5,
    mode: str = "pipelined",
    inner: int | None = None,
) -> LatencyStats:
    """Time `fn` cycling round-robin through `input_sets`.

    `mode="sync"`: one `mx.eval` + `mx.synchronize` per sample. This is the
    round-trip latency a caller sees, and on Apple GPUs it includes command-buffer
    commit/wait and GPU wake-up (often 100+ us), so it hides kernel differences.

    `mode="pipelined"` (default): each sample enqueues `inner` back-to-back calls
    and syncs once; the sample is total time / inner. This is the per-dispatch cost
    inside a busy model graph and is what the roofline uses.

    With one input set the inputs stay SLC-resident (warm). With a ring larger than
    the SLC every call reads evicted data (cold). The lock is re-entrant, so
    callers may already hold `gpu_benchmark_lock()`.
    """
    mx = _mx()
    n = len(input_sets)
    pos = 0

    def nxt() -> Sequence[Any]:
        nonlocal pos
        args = input_sets[pos % n]
        pos += 1
        return args

    with gpu_benchmark_lock():
        # Warm-up: at least `warmup` calls and at least WARMUP_MIN_US of wall time.
        t_start = time.perf_counter_ns()
        done = 0
        while done < warmup or (time.perf_counter_ns() - t_start) / 1e3 < WARMUP_MIN_US:
            mx.eval(fn(*nxt()))
            done += 1
            if done > 10_000:
                break
        mx.synchronize()
        if mode == "pipelined" and inner is None:
            t0 = time.perf_counter_ns()
            outs = [fn(*nxt()) for _ in range(8)]
            mx.eval(outs)
            mx.synchronize()
            est = (time.perf_counter_ns() - t0) / 1e3 / 8
            inner = int(max(1, min(MAX_INNER, math.ceil(PIPELINE_TARGET_US / max(est, 1e-3)))))
        samples: list[float] = []
        for _ in range(iters):
            if mode == "sync":
                args = nxt()
                t0 = time.perf_counter_ns()
                mx.eval(fn(*args))
                mx.synchronize()
                samples.append((time.perf_counter_ns() - t0) / 1e3)
            else:
                k = int(inner or 1)
                t0 = time.perf_counter_ns()
                outs = [fn(*nxt()) for _ in range(k)]
                mx.eval(outs)
                mx.synchronize()
                samples.append((time.perf_counter_ns() - t0) / 1e3 / k)
                del outs
    stats = summarize(samples)
    stats.mode = mode
    stats.inner = int(inner or 1)
    return stats


def measure_warm_cold(
    fn: Callable[..., Any],
    inputs: Sequence[Any],
    ring_bytes: int,
    iters: int = 50,
    warmup: int = 5,
    working_set_bytes: int | None = None,
    cold: bool = True,
    ring: list[tuple[Any, ...]] | None = None,
) -> dict[str, Any]:
    """Measure SLC-warm and DRAM-cold latency for one function on one workload."""
    out: dict[str, Any] = {}
    sync_iters = max(5, iters // 2)
    with gpu_benchmark_lock():
        out["warm"] = time_fn(fn, [tuple(inputs)], iters=iters, warmup=warmup).to_dict()
        out["warm_sync"] = time_fn(fn, [tuple(inputs)], iters=sync_iters, warmup=warmup, mode="sync").to_dict()
        if cold:
            ring = ring if ring is not None else build_cold_ring(inputs, ring_bytes, working_set_bytes)
            out["cold"] = time_fn(fn, ring, iters=iters, warmup=warmup).to_dict()
            out["cold_sync"] = time_fn(fn, ring, iters=sync_iters, warmup=warmup, mode="sync").to_dict()
            out["ring_copies"] = len(ring)
            out["ring_bytes"] = len(ring) * input_nbytes(inputs)
        else:
            out["cold"] = None
            out["cold_sync"] = None
    return out


def roofline_metrics(
    bytes_moved: int,
    flops: int,
    latency_us: float,
    peak_gbps: float | None,
    peak_tflops: float | None,
) -> dict[str, Any]:
    """Achieved GB/s and TFLOP/s, % of DRAM and ALU peak, arithmetic intensity and the bound side."""
    sec = latency_us * 1e-6 if latency_us and latency_us > 0 else float("nan")
    gbps = bytes_moved / sec / 1e9 if bytes_moved else 0.0
    tflops = flops / sec / 1e12 if flops else 0.0
    ai = (flops / bytes_moved) if bytes_moved else float("inf")
    out: dict[str, Any] = {
        "bytes": int(bytes_moved),
        "flops": int(flops),
        "latency_us": latency_us,
        "achieved_gbps": gbps,
        "achieved_tflops": tflops,
        "arithmetic_intensity": ai,
        "pct_dram_roofline": None,
        "pct_alu_roofline": None,
        "ridge_point": None,
        "bound": None,
        "attainable_tflops": None,
    }
    if peak_gbps and peak_tflops:
        ridge = peak_tflops * 1e12 / (peak_gbps * 1e9)
        out["ridge_point"] = ridge
        out["pct_dram_roofline"] = 100.0 * gbps / peak_gbps
        out["pct_alu_roofline"] = 100.0 * tflops / peak_tflops
        out["bound"] = "memory" if ai < ridge else "compute"
        out["attainable_tflops"] = min(peak_tflops, ai * peak_gbps / 1e3)
    return out


def occupancy(
    dispatch: DispatchConfig | None,
    gpu_cores: int | None,
    pipeline: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Grid vs GPU-core occupancy for an `mx.fast.metal_kernel` dispatch.

    MLX's `grid` counts threads (dispatchThreads), not threadgroups, so the number
    of threadgroups is ceil(grid / threadgroup) per axis. `waves` < 1 means some GPU
    cores get no work at all.
    """
    if dispatch is None:
        return None
    grid = tuple(int(g) for g in dispatch.grid)
    tg = tuple(int(t) for t in dispatch.threadgroup)
    tg_threads = math.prod(tg)
    total_threads = math.prod(grid)
    total_tgs = math.prod(math.ceil(g / max(1, t)) for g, t in zip(grid, tg))
    out: dict[str, Any] = {
        "kernel_name": dispatch.kernel_name,
        "grid": list(grid),
        "threadgroup": list(tg),
        "threads_per_threadgroup": tg_threads,
        "total_threads": total_threads,
        "total_threadgroups": total_tgs,
        "gpu_cores": gpu_cores,
        "waves": (total_tgs / gpu_cores) if gpu_cores else None,
        "simdgroups_per_threadgroup": math.ceil(tg_threads / 32),
        "max_total_threads_per_threadgroup": None,
        "thread_execution_width": None,
        "static_threadgroup_memory_length": None,
        "register_pressure_capped": None,
        "threadgroup_exceeds_pipeline_limit": None,
    }
    if pipeline and pipeline.get("ok"):
        mt = pipeline.get("max_total_threads_per_threadgroup")
        out["max_total_threads_per_threadgroup"] = mt
        out["thread_execution_width"] = pipeline.get("thread_execution_width")
        out["static_threadgroup_memory_length"] = pipeline.get("static_threadgroup_memory_length")
        if mt:
            out["register_pressure_capped"] = mt < 1024
            out["threadgroup_exceeds_pipeline_limit"] = tg_threads > mt
    return out
