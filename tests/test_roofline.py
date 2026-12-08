"""Latency harness, cold ring, roofline math, occupancy and diagnosis tags."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import requires_metal

from mlx_kda.contract import DispatchConfig
from mlx_kda.diagnose import (
    COMPUTE_BOUND,
    CONTIGUOUS_COPY_OVERHEAD,
    DISPATCH_OVERHEAD_BOUND,
    MEMORY_BANDWIDTH_BOUND,
    REGISTER_PRESSURE_CAPPED,
    SLC_CACHE_MIRAGE,
    UNDER_OCCUPIED_GRID,
    diagnose,
    tag_names,
)
from mlx_kda.hardware import MIB, detect_hardware
from mlx_kda.lock import gpu_benchmark_lock
from mlx_kda.roofline import (
    build_cold_ring,
    input_nbytes,
    measure_warm_cold,
    occupancy,
    plan_cold_ring,
    roofline_metrics,
    summarize,
    time_fn,
)


def test_summarize_percentiles():
    s = summarize([float(i) for i in range(1, 101)])
    assert s.median_us == 50.5 and s.p95_us == 95.0 and s.min_us == 1.0 and s.n == 100


def test_plan_cold_ring_spans_ring_bytes():
    assert plan_cold_ring(1 * MIB, 160 * MIB) == 161
    assert plan_cold_ring(400 * MIB, 160 * MIB) == 2  # one set already bigger than the ring
    assert plan_cold_ring(1024, 160 * MIB) == 4096  # capped
    # Never more than a quarter of the working set.
    assert plan_cold_ring(1 * MIB, 160 * MIB, working_set_bytes=64 * MIB) == 16


def test_roofline_math():
    # 410 GB/s, 14.7 TFLOP/s -> ridge ~35.9 FLOP/byte.
    r = roofline_metrics(bytes_moved=410_000_000, flops=410_000_000, latency_us=2000.0, peak_gbps=410.0, peak_tflops=14.7)
    assert r["achieved_gbps"] == pytest.approx(205.0)
    assert r["pct_dram_roofline"] == pytest.approx(50.0)
    assert r["arithmetic_intensity"] == 1.0
    assert r["ridge_point"] == pytest.approx(14.7e12 / 410e9)
    assert r["bound"] == "memory"
    assert r["attainable_tflops"] == pytest.approx(0.41)
    c = roofline_metrics(bytes_moved=1_000_000, flops=10**10, latency_us=1000.0, peak_gbps=410.0, peak_tflops=14.7)
    assert c["bound"] == "compute" and c["pct_alu_roofline"] == pytest.approx(100 * 10 / 14.7)
    off = roofline_metrics(1000, 10, 1.0, None, None)
    assert off["bound"] is None and off["pct_dram_roofline"] is None


def test_occupancy_waves_and_register_cap():
    cfg = DispatchConfig("k", "", grid=(32 * 4, 1, 1), threadgroup=(32, 1, 1))
    o = occupancy(cfg, gpu_cores=32)
    assert o["total_threadgroups"] == 4 and o["waves"] == pytest.approx(0.125)
    cfg2 = DispatchConfig("k", "", grid=(1000, 7, 1), threadgroup=(256, 2, 1))
    o2 = occupancy(cfg2, 32, {"ok": True, "max_total_threads_per_threadgroup": 448,
                              "thread_execution_width": 32, "static_threadgroup_memory_length": 0})
    assert o2["total_threadgroups"] == 4 * 4  # ceil(1000/256) * ceil(7/2)
    assert o2["register_pressure_capped"] is True
    assert o2["threadgroup_exceeds_pipeline_limit"] is True  # 512 threads > 448
    assert occupancy(None, 32) is None


def test_diagnose_tags():
    occ = {"waves": 0.25, "total_threadgroups": 8, "gpu_cores": 32, "register_pressure_capped": True,
           "max_total_threads_per_threadgroup": 640, "threads_per_threadgroup": 256,
           "threadgroup_exceeds_pipeline_limit": False}
    warm = {"median_us": 10.0}
    cold = {"median_us": 20.0}
    wr = roofline_metrics(16 * MIB, 4 * MIB, 10.0, 410.0, 14.7)
    cr = roofline_metrics(16 * MIB, 4 * MIB, 20.0, 410.0, 14.7)
    tags = tag_names(diagnose(warm=warm, cold=cold, warm_roofline=wr, cold_roofline=cr, occupancy=occ,
                              peak_gbps=410.0, strided_slowdown=2.0, dispatch_floor_us=8.0))
    assert set(tags) == {UNDER_OCCUPIED_GRID, REGISTER_PRESSURE_CAPPED, SLC_CACHE_MIRAGE,
                         MEMORY_BANDWIDTH_BOUND, CONTIGUOUS_COPY_OVERHEAD, DISPATCH_OVERHEAD_BOUND}
    cb = roofline_metrics(1 * MIB, 10**11, 10_000.0, 410.0, 14.7)
    tags2 = tag_names(diagnose(warm={"median_us": 10_000.0}, cold={"median_us": 10_100.0},
                               warm_roofline=cb, cold_roofline=cb, peak_gbps=410.0, dispatch_floor_us=8.0))
    assert tags2 == [COMPUTE_BOUND]


@requires_metal
def test_cold_ring_buffers_are_distinct_and_large():
    import mlx.core as mx

    x = mx.random.normal((4 * MIB // 4,))
    mx.eval(x)
    ring = build_cold_ring((x, 3), ring_bytes=160 * MIB)
    assert len(ring) == plan_cold_ring(4 * MIB, 160 * MIB) == 41
    assert len(ring) * input_nbytes((x,)) >= 160 * MIB
    addrs = {np.frombuffer(memoryview(s[0]), dtype=np.uint8).ctypes.data for s in ring}
    assert len(addrs) == len(ring)  # every clone has its own buffer
    assert all(s[1] == 3 for s in ring)  # non-array args pass through
    assert np.array_equal(np.array(ring[-1][0]), np.array(x))


@requires_metal
def test_time_fn_modes():
    import mlx.core as mx

    x = mx.random.normal((1 << 16,))
    mx.eval(x)
    p = time_fn(lambda a: a * 2, [(x,)], iters=10)
    s = time_fn(lambda a: a * 2, [(x,)], iters=10, mode="sync")
    assert p.mode == "pipelined" and p.inner >= 1 and p.n == 10 and p.median_us > 0
    assert s.mode == "sync" and s.inner == 1
    # A synchronous round trip always costs at least the pipelined per-dispatch time.
    assert s.median_us > p.median_us


@requires_metal
def test_slc_cold_vs_warm_on_live_gpu():
    """A read-only reduction over an SLC-sized input: cold must respect the DRAM roofline,
    and the warm number shows the SLC mirage (warm faster than cold or above the DRAM peak)."""
    import mlx.core as mx

    hw = detect_hardware()
    peak = hw.peak_gbps
    nbytes = max(8 * MIB, (hw.slc_bytes or 16 * MIB) // 2)
    x = mx.random.normal((64, nbytes // 4 // 64))
    mx.eval(x)
    fn = lambda a: mx.sum(a, axis=-1)  # noqa: E731
    ratios, warm_gbps, cold_gbps = [], [], []
    with gpu_benchmark_lock():
        ring = build_cold_ring((x,), hw.cold_ring_bytes)
        for _ in range(3):
            r = measure_warm_cold(fn, (x,), hw.cold_ring_bytes, iters=30, ring=ring)
            ratios.append(r["cold"]["median_us"] / r["warm"]["median_us"])
            warm_gbps.append(nbytes / r["warm"]["median_us"] / 1e3)
            cold_gbps.append(nbytes / r["cold"]["median_us"] / 1e3)
    assert r["ring_bytes"] >= hw.cold_ring_bytes
    if peak:
        assert max(cold_gbps) <= 1.10 * peak, f"cold {cold_gbps} GB/s exceeds DRAM peak {peak}"
        assert max(ratios) >= 1.25 or max(warm_gbps) > peak, (ratios, warm_gbps, cold_gbps)
