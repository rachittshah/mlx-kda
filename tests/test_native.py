"""Tests for mlx_kda.native and the runtime-compiled Metal helper."""

from __future__ import annotations

import sys
from pathlib import Path

# The shared .venv's editable install points at the main checkout; make sure the
# package under test is the one in this tree.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
for _mod in [m for m in sys.modules if m == "mlx_kda" or m.startswith("mlx_kda.")]:
    if not str(getattr(sys.modules[_mod], "__file__", "") or "").startswith(str(_SRC)):
        del sys.modules[_mod]

import platform  # noqa: E402

import pytest  # noqa: E402
from conftest import requires_metal, requires_mlx  # noqa: E402

from mlx_kda import native  # noqa: E402
from mlx_kda.contract import DispatchConfig  # noqa: E402

TRIVIAL_MSL = """
#include <metal_stdlib>
using namespace metal;
kernel void trivial_copy(const device float* x [[buffer(0)]],
                         device float* y [[buffer(1)]],
                         uint tid [[thread_position_in_grid]]) {
  y[tid] = x[tid] * 2.0f;
}
"""


def high_register_msl(n: int) -> str:
    """Kernel keeping `n` floats live across a runtime-length loop.

    The array is only indexed with compile-time constants (fully unrolled), so
    it lives in registers; the loop trip count and mixing factors come from
    buffers, so the compiler cannot fold or shrink the live set.
    """
    load = "\n".join(f"  float a{i} = x[base + {i}u];" for i in range(n))
    mix = "\n".join(f"    a{i} = fma(a{i}, f, a{(i + 1) % n});" for i in range(n))
    reduce = " + ".join(f"a{i} * w[{i}]" for i in range(n))
    return f"""
#include <metal_stdlib>
using namespace metal;
kernel void high_reg(const device float* x [[buffer(0)]],
                     const device float* w [[buffer(1)]],
                     const device uint* rounds [[buffer(2)]],
                     device float* y [[buffer(3)]],
                     uint tid [[thread_position_in_grid]]) {{
  uint base = tid * {n}u;
{load}
  uint r_end = rounds[0];
  for (uint r = 0; r < r_end; ++r) {{
    float f = w[{n} + r];
{mix}
  }}
  y[tid] = {reduce};
}}
"""


def test_native_module_under_test_is_this_tree():
    assert Path(native.__file__).resolve().is_relative_to(_SRC.resolve())


def test_cache_dir_reads_env_at_call_time(monkeypatch, tmp_path):
    monkeypatch.setenv("MLX_KDA_CACHE_DIR", str(tmp_path / "a"))
    assert native.cache_dir() == tmp_path / "a"
    monkeypatch.delenv("MLX_KDA_CACHE_DIR")
    assert native.cache_dir() == Path.home() / ".cache" / "mlx-kda"


@requires_metal
def test_load_native_compiles_and_caches():
    lib = native.load_native()
    assert lib is not None, native.last_build_error()
    assert lib.mlxkda_abi_version() == 1
    assert native.metal_available()
    path = native._dylib_path()
    assert path.exists()
    assert path.parent == native.cache_dir()
    mtime = path.stat().st_mtime_ns
    builds = native.build_count()

    # In-process memo hit.
    assert native.load_native() is lib
    # Disk cache hit: clear the memo, reload, and confirm clang++ did not run again.
    native._LOADED.clear()
    lib2 = native.load_native()
    assert lib2 is not None
    assert lib2.mlxkda_abi_version() == 1
    assert native.build_count() == builds
    assert native._dylib_path() == path
    assert path.stat().st_mtime_ns == mtime


@requires_metal
def test_query_gpu_info_live():
    info = native.query_gpu_info()
    assert set(native._GPU_INFO_KEYS) <= set(info)
    assert info["available"] is True
    assert info["backend"] == "metal"
    assert info["has_unified_memory"] is True
    assert isinstance(info["gpu_core_count"], int) and info["gpu_core_count"] > 0
    assert isinstance(info["performance_statistics"], dict)
    assert "Device Utilization %" in info["performance_statistics"]
    assert len(info["max_threads_per_threadgroup"]) == 3
    assert info["max_threads_per_threadgroup"][0] == 1024
    assert set(info["supports_counter_sampling"]) == {"stage", "dispatch", "draw", "blit", "tile"}
    assert set(info["supports_family"]) == {"apple7", "apple8", "apple9", "metal3"}
    assert isinstance(info["counter_sets"], list)
    if info["model"] != "Apple M4 Max":
        pytest.skip(f"exact-value checks are for Apple M4 Max, got {info['model']!r}")
    assert info["gpu_core_count"] == 32
    assert info["metal_plugin_name"].startswith("AGXMetal")
    assert info["architecture"] == "applegpu_g16s"
    assert info["supports_family"]["apple9"] is True


def test_query_gpu_info_degrades_off_macos(monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(native, "_LOADED", {})
    info = native.query_gpu_info()
    assert info["available"] is False
    assert info["backend"] in {"mlx-cuda", "mlx-cpu", "none"}
    assert set(native._GPU_INFO_KEYS) <= set(info)
    assert native.load_native() is None
    assert native.metal_available() is False
    assert "macOS" in (native.last_build_error() or "")
    assert native.introspect_pipeline(TRIVIAL_MSL, "trivial_copy")["ok"] is False
    m = native.measure_gpu_command_overhead_us(5)
    assert m["ok"] is False and m["empty_dispatch_us"] is None


@requires_metal
def test_fallback_and_live_key_sets_match(monkeypatch):
    live = native.query_gpu_info()
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    fallback = native.query_gpu_info()
    assert set(native._GPU_INFO_KEYS) <= set(live)
    assert set(live) == set(fallback)


@requires_metal
def test_introspect_trivial_kernel():
    r = native.introspect_pipeline(TRIVIAL_MSL, "trivial_copy")
    assert r["ok"] is True, r
    assert r["error"] is None
    assert r["compile_ms"] > 0
    assert r["max_total_threads_per_threadgroup"] == 1024
    assert r["thread_execution_width"] == 32
    assert r["static_threadgroup_memory_length"] == 0


@requires_metal
def test_introspect_reports_static_threadgroup_memory():
    src = """
#include <metal_stdlib>
using namespace metal;
kernel void uses_smem(const device float* x [[buffer(0)]], device float* y [[buffer(1)]],
                      uint tid [[thread_position_in_threadgroup]], uint gid [[thread_position_in_grid]]) {
  threadgroup float smem[256];
  smem[tid & 255u] = x[gid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  y[gid] = smem[(tid + 1u) & 255u];
}
"""
    r = native.introspect_pipeline(src, "uses_smem")
    assert r["ok"] is True, r
    assert r["static_threadgroup_memory_length"] == 256 * 4


HIGH_REG_N = 256


@requires_metal
def test_introspect_high_register_kernel_lowers_max_threads():
    # Observed on Apple M4 Max: max_total_threads_per_threadgroup == 1024 for all of
    #   - N=64..512 live scalars / float4s mixed in a runtime-length loop (this kernel),
    #   - 512 and 1024 live float4s held across threadgroup_barrier (pipeline build ~1.9 s,
    #     so the backend does compile them),
    #   - private float acc[N] with runtime indices up to N=16384 (N>=65536 fails with
    #     "Compute function exceeds available stack space"),
    #   - 8..256 simdgroup_float8x8 accumulators, 4..32 KB static threadgroup memory.
    # Hypothesis (unconfirmed): M3+ Dynamic Caching allocates registers at runtime, so the
    # compile-time limit stays at 1024. Older chips are expected to report less.
    r = native.introspect_pipeline(high_register_msl(HIGH_REG_N), "high_reg")
    assert r["ok"] is True, r
    assert r["pipeline_ms"] > 0
    if r["max_total_threads_per_threadgroup"] >= 1024:
        pytest.xfail(
            f"{r['max_total_threads_per_threadgroup']} on this GPU: register pressure does not lower "
            "max_total_threads_per_threadgroup here (observed on Apple M4 Max / applegpu_g16s)"
        )
    assert r["max_total_threads_per_threadgroup"] < 1024, r


@requires_metal
@pytest.mark.parametrize("cap", [256, 640])
def test_introspect_reports_declared_threadgroup_cap(cap):
    # Shows the reported limit is read from the compiled pipeline, not a constant.
    src = f"""
#include <metal_stdlib>
using namespace metal;
[[kernel, max_total_threads_per_threadgroup({cap})]]
void capped(const device float* x [[buffer(0)]], device float* y [[buffer(1)]],
            uint tid [[thread_position_in_grid]]) {{
  y[tid] = x[tid];
}}
"""
    r = native.introspect_pipeline(src, "capped")
    assert r["ok"] is True, r
    assert r["max_total_threads_per_threadgroup"] == cap
    assert r["max_total_threads_per_threadgroup"] < 1024


@requires_metal
def test_introspect_broken_msl_reports_errors():
    r = native.introspect_pipeline("kernel void broken( { this is not msl", "broken")
    assert r["ok"] is False
    assert r["compiler_messages"]
    assert r["max_total_threads_per_threadgroup"] is None


@requires_metal
def test_introspect_missing_function():
    r = native.introspect_pipeline(TRIVIAL_MSL, "no_such_fn")
    assert r["ok"] is False
    assert "trivial_copy" in r["error"]


@requires_metal
def test_wrap_body_only_config_compiles():
    cfg = DispatchConfig(
        kernel_name="axpy",
        msl_source=(
            "uint i = thread_position_in_grid.x;\n"
            "uint lane = thread_index_in_simdgroup;\n"
            "y[i] = static_cast<bfloat16_t>(float(a[0]) * float(x[i]) + float(lane));"
        ),
        grid=(1024, 1, 1),
        threadgroup=(256, 1, 1),
    )
    src, fn = native.wrap_mlx_body_to_msl(cfg, inputs=[("a", "float32"), ("x", "bfloat16")], outputs=[("y", "bfloat16")])
    assert fn == "axpy"
    assert "typedef bfloat bfloat16_t;" in src
    assert "uint3 thread_position_in_grid [[thread_position_in_grid]]" in src
    assert "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]" in src
    assert "threadgroup_position_in_grid" not in src
    r = native.introspect_pipeline(src, fn)
    assert r["ok"] is True, (r, src)


@requires_metal
def test_wrap_body_with_shape_strides_and_header():
    cfg = DispatchConfig(
        kernel_name="strided",
        msl_header="inline float twice(float v) { return 2.0f * v; }",
        msl_source=(
            "uint e = thread_position_in_grid.x;\n"
            "auto loc = elem_to_loc(e, x_shape, x_strides, x_ndim);\n"
            "out[e] = twice(x[loc]);"
        ),
    )
    src, fn = native.wrap_mlx_body_to_msl(cfg, inputs=["x"], outputs=["out"])
    r = native.introspect_pipeline(src, fn)
    assert r["ok"] is True, (r, src)


def test_wrap_body_only_requires_inputs():
    cfg = DispatchConfig(kernel_name="k", msl_source="y[0] = 1;")
    with pytest.raises(ValueError):
        native.wrap_mlx_body_to_msl(cfg)


@requires_metal
def test_wrap_full_source_config():
    body = TRIVIAL_MSL.replace("#include <metal_stdlib>\nusing namespace metal;\n", "")
    cfg = DispatchConfig(kernel_name="trivial_copy", msl_source=body, is_body_only=False)
    src, fn = native.wrap_mlx_body_to_msl(cfg)
    assert fn == "trivial_copy"
    assert src.startswith("#include <metal_stdlib>")
    assert native.introspect_pipeline(src, fn)["ok"] is True


@requires_metal
@requires_mlx
@requires_metal
@requires_mlx
def test_capture_plain_kernel_without_template_or_header():
    import mlx.core as mx

    kernel = mx.fast.metal_kernel(
        name="mlxkda_capture_plain",
        input_names=["x"],
        output_names=["y"],
        source="uint i = thread_position_in_grid.x;\ny[i] = x[i] * 2;",
    )

    def run():
        x = mx.ones((32,), dtype=mx.float32)
        (y,) = kernel(
            inputs=[x], grid=(32, 1, 1), threadgroup=(32, 1, 1),
            output_shapes=[(32,)], output_dtypes=[mx.float32], verbose=True,
        )
        mx.eval(y)

    captured = native.capture_mlx_kernel_msl(run)
    assert [fn for _, fn in captured] == ["custom_kernel_mlxkda_capture_plain_float_float"]
    r = native.introspect_pipeline(*captured[0])
    assert r["ok"] is True, r


@requires_metal
@requires_mlx
@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_capture_mlx_kernel_msl_roundtrip(dtype_name):
    import mlx.core as mx

    dtype = getattr(mx, dtype_name)
    header = "inline float scale_by(float v) { return v * 3.0f; }"
    kernel = mx.fast.metal_kernel(
        name=f"mlxkda_capture_{dtype_name}",
        input_names=["x"],
        output_names=["y"],
        header=header,
        source="uint i = thread_position_in_grid.x;\ny[i] = static_cast<T>(scale_by(float(x[i])));",
    )

    def run():
        x = mx.arange(64, dtype=dtype)
        (y,) = kernel(
            inputs=[x],
            template=[("T", dtype)],
            grid=(64, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(64,)],
            output_dtypes=[dtype],
            verbose=True,
        )
        mx.eval(y)
        assert float(y[2].item()) == 6.0

    captured = native.capture_mlx_kernel_msl(run, header=header)
    assert len(captured) == 1, captured
    src, fn = captured[0]
    assert fn.startswith(f"custom_kernel_mlxkda_capture_{dtype_name}")
    r = native.introspect_pipeline(src, fn)
    assert r["ok"] is True, (r, src)
    assert r["max_total_threads_per_threadgroup"] == 1024


@requires_metal
def test_measure_gpu_command_overhead():
    m = native.measure_gpu_command_overhead_us(50)
    assert m["ok"] is True, m
    assert m["iters"] == 50
    med = m["empty_dispatch_us"]["median"]
    assert 0 < med < 5000
    assert m["empty_dispatch_us"]["min"] <= med <= m["empty_dispatch_us"]["p95"]
    assert m["cpu_roundtrip_us"]["median"] >= med
    if m["gpu_timestamp_supported"] and m["counter_error"] is None:
        assert m["timestamp_period_ns"] > 0
        c = m["counter_dispatch_us"]["median"]
        # Same order of magnitude as GPUEndTime - GPUStartTime (unit sanity check).
        assert 0 < c < 5000
        assert c < med * 20
    else:
        assert m["counter_dispatch_us"] is None
        assert m["counter_error"]



