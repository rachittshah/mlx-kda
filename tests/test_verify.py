"""Tests for the 5-gate verifier using real Metal toy kernels."""

from __future__ import annotations

import json
import math

import pytest
from conftest import requires_metal

from mlx_kda.verify import GATE_NAMES, GateResult, VerifyReport, compare_outputs, json_safe, verify_task


def _summary(report: VerifyReport) -> dict[str, str]:
    return report.to_dict()["summary"]


@requires_metal
def test_good_scale_passes_all_gates():
    from _tasks import make_scale_task

    report = verify_task(make_scale_task("good"))
    assert report.passed, report.to_dict()
    assert _summary(report) == {g: "pass" for g in GATE_NAMES}
    strided = report.gate("strided")
    assert "strided_slowdown" in strided.details
    assert isinstance(strided.details["contiguous_copy_overhead"], bool)
    json.dumps(report.to_dict(), allow_nan=False)


@requires_metal
def test_good_softmax_passes_all_gates():
    from _tasks import make_softmax_task

    report = verify_task(make_softmax_task("good"))
    assert report.passed, report.to_dict()
    cases = {c["case"] for c in report.gate("special_values").details["cases"]}
    assert {"zeros", "x100", "x1000", "neg_inf_mask"} <= cases


@requires_metal
def test_baseline_mode_verifies_baseline_fn():
    from _tasks import make_scale_task

    calls = {"n": 0}
    task = make_scale_task("oob_read")  # broken candidate must not matter in baseline mode
    base = task.baseline_fn

    def counting(x):
        calls["n"] += 1
        return base(x)

    task.baseline_fn = counting
    report = verify_task(task, fn="baseline")
    assert report.passed, report.to_dict()
    assert calls["n"] > 0


@requires_metal
@pytest.mark.parametrize(
    "factory,variant,failing_gate",
    [
        ("scale", "overfit", "accuracy"),
        ("scale", "assumes_contiguous", "strided"),
        ("scale", "nondeterministic", "determinism"),
        ("softmax", "unstable", "special_values"),
    ],
)
def test_broken_variant_fails_only_intended_gate(factory, variant, failing_gate):
    from _tasks import make_scale_task, make_softmax_task

    task = (make_scale_task if factory == "scale" else make_softmax_task)(variant)
    report = verify_task(task)
    assert not report.passed
    expected = {g: "pass" for g in GATE_NAMES}
    expected[failing_gate] = "fail"
    assert _summary(report) == expected, report.to_dict()
    json.dumps(report.to_dict(), allow_nan=False)


@requires_metal
def test_overfit_fails_on_holdout_only():
    from _tasks import make_scale_task

    g = verify_task(make_scale_task("overfit"), gates=["accuracy"]).gate("accuracy")
    assert not g.passed
    assert g.details["holdout_failed"] is True
    assert g.details["training_failed"] is False
    failed = {c["workload"] for c in g.details["cases"] if not c["passed"]}
    assert failed == {"vec_1000", "mat_33x77"}


@requires_metal
def test_oob_read_caught_by_canary():
    # Only the canary gate is asserted: outside the canary the out-of-bounds
    # read sees whatever memory follows the buffer, which is not deterministic.
    from _tasks import make_scale_task

    g = verify_task(make_scale_task("oob_read"), gates=["canary"]).gate("canary")
    assert not g.passed
    nan_cases = [c for c in g.details["cases"] if c["fill"] == "nan"]
    assert nan_cases and all(not c["passed"] and c["out_of_bounds_read_suspected"] for c in nan_cases)
    assert all(c["guard_intact"] for c in g.details["cases"])


@requires_metal
def test_canary_detects_out_of_bounds_write():
    import mlx.core as mx

    from _tasks import make_scale_task

    task = make_scale_task("good")
    # Output is correct, but thread 0 casts away const and writes one element
    # before the input, i.e. into the canary guard region.
    body = (
        "uint i = thread_position_in_grid.x;\n"
        "    out[i] = x[i] * 2.0f + 1.0f;\n"
        "    if (i == 0) { ((device float*)x)[-1] = 0.0f; }"
    )
    k = mx.fast.metal_kernel(name="mlxkda_test_oob_write", input_names=["x"], output_names=["out"], source=body)

    def writer(x):
        return k(inputs=[x], grid=(x.size, 1, 1), threadgroup=(256, 1, 1),
                 output_shapes=[x.shape], output_dtypes=[x.dtype])[0]

    g = verify_task(task, gates=["canary"], fn=writer).gate("canary")
    assert not g.passed
    assert all(c["allclose"] for c in g.details["cases"])
    assert not any(c["guard_intact"] for c in g.details["cases"])


@requires_metal
def test_canary_detects_out_of_bounds_write_past_end():
    import mlx.core as mx

    from _tasks import make_scale_task

    task = make_scale_task("good")
    body = (
        "uint i = thread_position_in_grid.x;\n"
        "    out[i] = x[i] * 2.0f + 1.0f;\n"
        "    if (i == threads_per_grid.x - 1u) { ((device float*)x)[i + 1u] = 0.0f; }"
    )
    k = mx.fast.metal_kernel(name="mlxkda_test_oob_write_end", input_names=["x"], output_names=["out"], source=body)

    def writer(x):
        return k(inputs=[x], grid=(x.size, 1, 1), threadgroup=(256, 1, 1),
                 output_shapes=[x.shape], output_dtypes=[x.dtype])[0]

    g = verify_task(task, gates=["canary"], fn=writer).gate("canary")
    assert not g.passed
    assert all(c["allclose"] for c in g.details["cases"])
    assert not any(c["guard_intact"] for c in g.details["cases"])


@requires_metal
def test_special_values_rejects_nan_where_ref_is_neg_inf():
    import mlx.core as mx

    from _tasks import make_softmax_task

    def log_softmax_ref(x):
        m = mx.max(x, axis=-1, keepdims=True)
        shifted = x - m
        return shifted - mx.log(mx.sum(mx.exp(shifted), axis=-1, keepdims=True))

    def sabotaged_nan_on_neginf(x):
        out = log_softmax_ref(x)
        return mx.where(mx.isinf(x), mx.array(float("nan"), dtype=x.dtype), out)

    task = make_softmax_task("good")
    task.reference_fn = log_softmax_ref
    task.baseline_fn = log_softmax_ref

    good_gate = verify_task(task, gates=["special_values"], fn=log_softmax_ref).gate("special_values")
    assert good_gate.passed, good_gate.to_dict()

    bad_gate = verify_task(task, gates=["special_values"], fn=sabotaged_nan_on_neginf).gate("special_values")
    assert not bad_gate.passed, bad_gate.to_dict()
    neg_inf_cases = [c for c in bad_gate.details["cases"] if c["case"] == "neg_inf_mask"]
    assert neg_inf_cases and all(not c["passed"] and c["nan_mismatch"] for c in neg_inf_cases)


@requires_metal
def test_nondeterministic_reports_distinct_outputs():
    from _tasks import make_scale_task

    g = verify_task(make_scale_task("nondeterministic"), gates=["determinism"]).gate("determinism")
    assert not g.passed
    assert g.details["distinct_outputs"] == 2


@requires_metal
def test_exceptions_become_failed_gates():
    from _tasks import make_scale_task

    def boom(*_):
        raise RuntimeError("kernel exploded")

    report = verify_task(make_scale_task("good"), fn=boom)
    assert not report.passed
    assert all(not g.passed and not g.skipped for g in report.gates)
    assert "kernel exploded" in json.dumps(report.to_dict())


@requires_metal
def test_custom_special_inputs_hook():
    import mlx.core as mx

    from _tasks import make_scale_task

    task = make_scale_task("good")
    task.metadata["make_special_inputs"] = lambda params, seed: [
        ("ones", (mx.ones(tuple(params["shape"]), dtype=mx.float32),))
    ]
    g = verify_task(task, gates=["special_values"]).gate("special_values")
    assert g.passed
    assert {c["case"] for c in g.details["cases"]} == {"ones"}


@requires_metal
def test_compare_outputs_flags_nan_and_shape():
    import mlx.core as mx

    ref = mx.array([1.0, 2.0, 3.0])
    ok = compare_outputs(ref + 1e-6, ref, 1e-4, 1e-4)
    assert ok["allclose"] and ok["shape_match"] and ok["max_abs_err"] < 1e-4

    bad = compare_outputs(mx.array([1.0, float("nan"), 3.0]), ref, 1e-4, 1e-4)
    assert bad["nan_mismatch"] and not bad["allclose"] and math.isinf(bad["max_abs_err"])

    shape = compare_outputs(mx.array([1.0, 2.0]), ref, 1e-4, 1e-4)
    assert not shape["shape_match"] and not shape["allclose"]

    tup = compare_outputs((ref, ref * 2), (ref, ref * 2), 1e-4, 1e-4)
    assert tup["allclose"] and tup["n_outputs"] == 2

    bf = compare_outputs(ref.astype(mx.bfloat16), ref, 1e-2, 1e-2)
    assert bf["allclose"] and bf["dtype"] == "mlx.core.bfloat16"


def test_json_safe_and_report_without_mlx_objects():
    assert json_safe({"a": float("inf"), "b": (1, float("nan"))}) == {"a": "inf", "b": [1, "nan"]}
    rep = VerifyReport(task="t", passed=False, gates=[GateResult("accuracy", False, details={"e": float("inf")})])
    d = rep.to_dict()
    json.dumps(d, allow_nan=False)
    assert d["summary"] == {"accuracy": "fail"}


def test_unknown_gate_rejected():
    from mlx_kda.contract import KernelTask

    task = KernelTask(
        name="t", title="t", category="c", upstream_source="s",
        reference_fn=lambda x: x, baseline_fn=lambda x: x, candidate_fn=lambda x: x,
        make_inputs=lambda p, s: (), workloads=[], estimate_bytes=lambda p: 0, estimate_flops=lambda p: 0,
    )
    with pytest.raises(ValueError):
        verify_task(task, gates=["nope"])


@requires_metal
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_half_precision_inputs_run_through_all_gates(dtype_name):
    import mlx.core as mx

    from _tasks import make_scale_task, make_softmax_task

    dtype = getattr(mx, dtype_name)
    for task in (make_scale_task("good"), make_softmax_task("good")):
        base_make = task.make_inputs
        task.make_inputs = lambda p, s, _m=base_make: tuple(x.astype(dtype) for x in _m(p, s))
        task.atol = task.rtol = 3e-2
        report = verify_task(task, fn="baseline")
        assert _summary(report) == {g: "pass" for g in GATE_NAMES}, report.to_dict()
        for g in report.gates:
            assert all("error" not in c for c in g.details.get("cases", [])), g.to_dict()
