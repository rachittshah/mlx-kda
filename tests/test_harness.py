"""End-to-end tests for harness.profile_task, task loading, and body introspection."""

from __future__ import annotations

import json
import textwrap

import pytest
from conftest import requires_metal

from mlx_kda.contract import KernelTask, WorkloadSpec
from mlx_kda.diagnose import UNDER_OCCUPIED_GRID
from mlx_kda.harness import infer_body_io, introspect_dispatch, load_task, profile_task


def test_infer_body_io():
    ins, outs = infer_body_io(
        "uint i = thread_position_in_grid.x;\n"
        "float v = x[i] + bias[0];\n"
        "out[i] = v * 2.0f;"
    )
    assert ins == ["x", "bias"]
    assert outs == ["out"]


def test_load_task_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_task(tmp_path / "missing")
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "task.py").write_text("x = 1\n")
    with pytest.raises(AttributeError, match="get_task"):
        load_task(bad)
    (bad / "task.py").write_text("def get_task(): return 42\n")
    with pytest.raises(TypeError, match="KernelTask"):
        load_task(bad / "task.py")


@requires_metal
def test_introspect_dispatch_with_real_task():
    from _tasks import make_scale_task

    task = make_scale_task("good")
    inputs = task.make_inputs(task.workloads[0].params, 0)
    cfg = task.candidate_dispatch(task.workloads[0].params)
    info = introspect_dispatch(cfg, inputs)
    assert info is not None and info["ok"] is True, info
    assert info["max_total_threads_per_threadgroup"] == 1024
    assert info["thread_execution_width"] == 32


@requires_metal
def test_profile_task_warm_cold_and_occupancy():
    from _tasks import make_scale_task

    task = make_scale_task("good")
    res = profile_task(
        task,
        workload_names=["vec_4096"],
        impls=("baseline", "candidate"),
        iters=10,
        warmup=2,
        cold=True,
    )
    json.dumps(res, allow_nan=False)
    assert res["task"] == task.name
    assert res["hardware"]["backend"] == "metal"
    assert res["dispatch_floor_us"] > 0
    assert res["gpu_command_overhead"]["ok"] is True
    wl = res["workloads"][0]
    assert wl["name"] == "vec_4096"
    assert wl["ring_copies"] >= 2
    cand = wl["impls"]["candidate"]
    assert cand["warm"]["median_us"] > 0
    assert cand["cold"]["median_us"] > 0
    assert cand["cold_roofline"]["achieved_gbps"] > 0
    assert cand["occupancy"]["total_threadgroups"] == 4096 // 256
    assert cand["pipeline"]["ok"] is True
    assert isinstance(cand["tags"], list)
    assert "candidate_vs_baseline_cold" in wl["speedups"]


@requires_metal
def test_profile_flags_under_occupied_grid():
    import mlx.core as mx

    from mlx_kda.contract import DispatchConfig

    body = "uint i = thread_position_in_grid.x;\nout[i] = x[i] + 1.0f;"
    k = mx.fast.metal_kernel(name="mlxkda_test_tiny_grid", input_names=["x"], output_names=["out"], source=body)
    task = KernelTask(
        name="tiny_grid",
        title="Tiny grid",
        category="toy",
        upstream_source="test",
        reference_fn=lambda x: x + 1,
        baseline_fn=lambda x: x + 1,
        candidate_fn=lambda x: k(inputs=[x], grid=(256, 1, 1), threadgroup=(256, 1, 1),
                               output_shapes=[x.shape], output_dtypes=[x.dtype])[0],
        make_inputs=lambda p, s: (mx.ones((256,), dtype=mx.float32),),
        workloads=[WorkloadSpec("tiny", {"n": 256})],
        estimate_bytes=lambda p: 2 * 4 * 256,
        estimate_flops=lambda p: 256,
        candidate_dispatch=lambda p: DispatchConfig("mlxkda_test_tiny_grid", body, grid=(256, 1, 1), threadgroup=(256, 1, 1)),
    )
    res = profile_task(task, impls=("candidate",), iters=8, warmup=2, cold=False, measure_strided=False)
    assert UNDER_OCCUPIED_GRID in res["workloads"][0]["impls"]["candidate"]["tags"]


@requires_metal
def test_load_task_from_written_file(tmp_path):
    tdir = tmp_path / "demo"
    tdir.mkdir()
    (tdir / "task.py").write_text(
        textwrap.dedent("""
        import mlx.core as mx
        from mlx_kda.contract import KernelTask, WorkloadSpec
        def get_task():
            return KernelTask(
                name="demo", title="Demo", category="toy", upstream_source="test",
                reference_fn=lambda x: x, baseline_fn=lambda x: x, candidate_fn=lambda x: x,
                make_inputs=lambda p, s: (mx.ones((p["n"],)),),
                workloads=[WorkloadSpec("s", {"n": 16})],
                estimate_bytes=lambda p: 128, estimate_flops=lambda p: 16,
            )
        """)
    )
    loaded = load_task(tdir)
    assert loaded.name == "demo"
