"""Five-gate verifier that checks a candidate kernel against the task reference.

Gates:
1. accuracy        every workload (training and holdout) x every seed.
2. strided         non-contiguous and transposed input views.
3. canary          NaN / sentinel guard regions around inputs (out-of-bounds reads and writes).
4. special_values  zeros, large magnitudes, -inf masks.
5. determinism     bitwise-identical output across repeated runs.

Gate 1 uses every workload by default. Gates 2-5 default to the training
(non-holdout) workloads so a shape-overfit kernel is reported by gate 1 only.

MLX is imported lazily so this module imports on hosts without MLX.
"""

from __future__ import annotations

import math
import statistics
import time
import traceback
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable, Sequence

from mlx_kda.contract import KernelTask, WorkloadSpec

GATE_NAMES = ("accuracy", "strided", "canary", "special_values", "determinism")


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


def json_safe(obj: Any) -> Any:
    """Convert numpy scalars, tuples and non-finite floats into strict-JSON values."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if math.isnan(obj):
            return "nan"
        if math.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        return obj
    try:  # numpy scalar types
        import numpy as np

        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return json_safe(float(obj))
    except Exception:  # pragma: no cover
        pass
    return str(obj)


@dataclass
class GateResult:
    """Outcome of one verification gate."""

    gate: str
    passed: bool
    skipped: bool = False
    details: dict[str, Any] = field(default_factory=dict)
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_safe(asdict(self))


@dataclass
class VerifyReport:
    """All gate results for one task."""

    task: str
    passed: bool
    gates: list[GateResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "passed": bool(self.passed),
            "gates": [g.to_dict() for g in self.gates],
            "summary": {g.gate: ("skipped" if g.skipped else ("pass" if g.passed else "fail")) for g in self.gates},
        }

    def gate(self, name: str) -> GateResult | None:
        for g in self.gates:
            if g.gate == name:
                return g
        return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mx():
    import mlx.core as mx

    return mx


def _has_mlx() -> bool:
    try:
        _mx()
        return True
    except Exception:
        return False


def _is_mx_array(x: Any) -> bool:
    try:
        return isinstance(x, _mx().array)
    except Exception:
        return False


def _is_float(x: Any) -> bool:
    mx = _mx()
    return _is_mx_array(x) and mx.issubdtype(x.dtype, mx.floating)


def _as_list(out: Any) -> list[Any]:
    if isinstance(out, (list, tuple)):
        return list(out)
    return [out]


def _eval(out: Any) -> None:
    mx = _mx()
    arrs = [o for o in _as_list(out) if _is_mx_array(o)]
    if arrs:
        mx.eval(*arrs)


def _to_np32(x: Any):
    """Copy an mx.array (any float/int dtype) to a float32 numpy array."""
    import numpy as np

    mx = _mx()
    if _is_mx_array(x):
        y = x.astype(mx.float32) if x.dtype != mx.float32 else x
        mx.eval(y)
        return np.array(y, copy=True)
    return np.asarray(x, dtype=np.float32)


def _ref_inputs(task: KernelTask, inputs: Sequence[Any]) -> tuple[Any, ...]:
    if not task.metadata.get("reference_fp32", True):
        return tuple(inputs)
    mx = _mx()
    return tuple(x.astype(mx.float32) if _is_float(x) else x for x in inputs)


def _run_reference(task: KernelTask, inputs: Sequence[Any]) -> list[Any]:
    out = task.reference_fn(*_ref_inputs(task, inputs))
    _eval(out)
    return _as_list(out)


def _run_fn(fn: Callable[..., Any], inputs: Sequence[Any]) -> list[Any]:
    out = fn(*inputs)
    _eval(out)
    return _as_list(out)


def _select_fn(task: KernelTask, fn: str | Callable[..., Any] | None) -> Callable[..., Any]:
    if callable(fn):
        return fn
    if fn in (None, "candidate"):
        return task.candidate_fn
    if fn == "baseline":
        return task.baseline_fn
    if fn == "reference":
        return task.reference_fn
    raise ValueError(f"fn must be 'candidate', 'baseline', 'reference' or a callable, got {fn!r}")


def _select_workloads(
    task: KernelTask, workloads: Iterable[str | WorkloadSpec] | None, include_holdout: bool
) -> list[WorkloadSpec]:
    all_w = list(task.workloads)
    if workloads is not None:
        by_name = {w.name: w for w in all_w}
        sel: list[WorkloadSpec] = []
        for w in workloads:
            if isinstance(w, WorkloadSpec):
                sel.append(w)
            elif w in by_name:
                sel.append(by_name[w])
            else:
                raise KeyError(f"unknown workload {w!r} for task {task.name}")
        return sel
    if include_holdout:
        return all_w
    train = [w for w in all_w if not w.is_holdout]
    return train or all_w


def _exc_summary(exc: BaseException) -> str:
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__, limit=6))
    try:  # keep home-directory paths out of reports that may be exported
        from pathlib import Path

        text = text.replace(str(Path.home()), "~")
    except Exception:  # pragma: no cover
        pass
    return text[-4000:]


def _failed_from_exc(gate: str, exc: BaseException, details: dict[str, Any]) -> GateResult:
    details = dict(details)
    details["error"] = _exc_summary(exc)
    return GateResult(gate=gate, passed=False, details=details, message=f"{type(exc).__name__}: {exc}")


def _skipped(gate: str, reason: str) -> GateResult:
    return GateResult(gate=gate, passed=True, skipped=True, details={"reason": reason}, message=reason)


def compare_outputs(out: Any, ref: Any, atol: float, rtol: float) -> dict[str, Any]:
    """Compare outputs (array or tuple/list of arrays) element-wise in float32.

    Errors are computed only where both values are finite; any NaN/inf mismatch
    sets `allclose` False so a NaN in the candidate can never pass.
    """
    import numpy as np

    outs, refs = _as_list(out), _as_list(ref)
    res: dict[str, Any] = {
        "max_abs_err": 0.0,
        "max_rel_err": 0.0,
        "allclose": True,
        "shape_match": len(outs) == len(refs),
        "dtype": None,
        "ref_dtype": None,
        "nan_mismatch": False,
        "inf_mismatch": False,
        "n_outputs": len(outs),
    }
    if not res["shape_match"]:
        res["allclose"] = False
        res["max_abs_err"] = math.inf
        res["max_rel_err"] = math.inf
        return res
    dtypes, ref_dtypes = [], []
    for o, r in zip(outs, refs):
        dtypes.append(str(getattr(o, "dtype", type(o).__name__)))
        ref_dtypes.append(str(getattr(r, "dtype", type(r).__name__)))
        a, b = _to_np32(o), _to_np32(r)
        if a.shape != b.shape:
            res["shape_match"] = False
            res["allclose"] = False
            res["max_abs_err"] = math.inf
            res["max_rel_err"] = math.inf
            continue
        a_nan, b_nan = np.isnan(a), np.isnan(b)
        a_inf, b_inf = np.isinf(a), np.isinf(b)
        if not np.array_equal(a_nan, b_nan):
            res["nan_mismatch"] = True
        if not np.array_equal(a_inf, b_inf) or not np.array_equal(a[a_inf & b_inf], b[a_inf & b_inf]):
            res["inf_mismatch"] = True
        fin = np.isfinite(a) & np.isfinite(b)
        if fin.any():
            diff = np.abs(a[fin].astype(np.float64) - b[fin].astype(np.float64))
            denom = np.abs(b[fin].astype(np.float64))
            rel = diff / np.maximum(denom, 1e-30)
            res["max_abs_err"] = max(res["max_abs_err"], float(diff.max()))
            res["max_rel_err"] = max(res["max_rel_err"], float(rel.max()))
            if not bool(np.all(diff <= atol + rtol * denom)):
                res["allclose"] = False
    if res["nan_mismatch"] or res["inf_mismatch"]:
        res["allclose"] = False
        res["max_abs_err"] = math.inf
        res["max_rel_err"] = math.inf
    res["dtype"] = dtypes[0] if len(dtypes) == 1 else dtypes
    res["ref_dtype"] = ref_dtypes[0] if len(ref_dtypes) == 1 else ref_dtypes
    return res


def _ok(cmp: dict[str, Any]) -> bool:
    return bool(cmp["allclose"] and cmp["shape_match"] and not cmp["nan_mismatch"] and not cmp["inf_mismatch"])


def _brief(cmp: dict[str, Any]) -> dict[str, Any]:
    keys = ("max_abs_err", "max_rel_err", "allclose", "shape_match", "nan_mismatch", "inf_mismatch")
    return {k: cmp[k] for k in keys}


# ---------------------------------------------------------------------------
# Gate 1: accuracy
# ---------------------------------------------------------------------------


def gate_accuracy(
    task: KernelTask,
    seeds: Sequence[int] = (0, 1, 2),
    workloads: Iterable[str | WorkloadSpec] | None = None,
    fn_under_test: Callable[..., Any] | None = None,
) -> GateResult:
    """Every workload (training and holdout) x every seed must match the reference."""
    gate = "accuracy"
    if not _has_mlx():
        return _skipped(gate, "MLX is not installed")
    fn = fn_under_test or task.candidate_fn
    details: dict[str, Any] = {"cases": [], "holdout_failed": False, "training_failed": False}
    try:
        for w in _select_workloads(task, workloads, include_holdout=True):
            for seed in seeds:
                inputs = task.make_inputs(w.params, seed)
                ref = _run_reference(task, inputs)
                try:
                    out = _run_fn(fn, inputs)
                    cmp = compare_outputs(out, ref, task.atol, task.rtol)
                    ok = _ok(cmp)
                    case = {"workload": w.name, "seed": seed, "holdout": w.is_holdout, "passed": ok, **_brief(cmp)}
                except Exception as exc:  # noqa: BLE001 - report, never crash
                    ok = False
                    case = {"workload": w.name, "seed": seed, "holdout": w.is_holdout, "passed": False,
                            "error": _exc_summary(exc)}
                details["cases"].append(case)
                if not ok:
                    details["holdout_failed" if w.is_holdout else "training_failed"] = True
    except Exception as exc:  # noqa: BLE001
        return _failed_from_exc(gate, exc, details)
    failed = [c for c in details["cases"] if not c["passed"]]
    passed = not failed
    msg = "all workloads x seeds match" if passed else (
        f"{len(failed)} case(s) failed: " + ", ".join(sorted({c['workload'] for c in failed}))
    )
    return GateResult(gate=gate, passed=passed, details=details, message=msg)


# ---------------------------------------------------------------------------
# Gate 2: strided / transposed views
# ---------------------------------------------------------------------------


def _strided_view(x: Any, seed: int):
    """Same values as x, laid out at stride 2 in the last axis with large noise in between."""
    mx = _mx()
    junk = (mx.random.normal(x.shape, key=mx.random.key(seed + 7919)) * 1.0e4).astype(x.dtype)
    big = mx.stack([x, junk], axis=-1).reshape(*x.shape[:-1], 2 * x.shape[-1])
    mx.eval(big)
    return big[..., ::2]


def _transposed_view(x: Any):
    """Same values as x, stored column-major (a swapaxes view of a contiguous transpose)."""
    mx = _mx()
    t = mx.contiguous(mx.swapaxes(x, -1, -2))
    mx.eval(t)
    return mx.swapaxes(t, -1, -2)


def _median_time(fn: Callable[..., Any], inputs: Sequence[Any], iters: int) -> float:
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _run_fn(fn, inputs)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def gate_strided(
    task: KernelTask,
    seed: int = 0,
    workloads: Iterable[str | WorkloadSpec] | None = None,
    fn_under_test: Callable[..., Any] | None = None,
    timing_iters: int = 10,
) -> GateResult:
    """Candidate on strided/transposed views must match the reference on contiguous inputs."""
    gate = "strided"
    if not _has_mlx():
        return _skipped(gate, "MLX is not installed")
    from mlx_kda.lock import gpu_benchmark_lock

    fn = fn_under_test or task.candidate_fn
    details: dict[str, Any] = {"cases": [], "timing": []}
    any_case = False
    try:
        for w in _select_workloads(task, workloads, include_holdout=False):
            inputs = task.make_inputs(w.params, seed)
            ref = _run_reference(task, inputs)
            idx = [i for i, x in enumerate(inputs) if _is_mx_array(x) and x.ndim >= 1]
            if not idx:
                continue
            variants = [("strided", lambda x: _strided_view(x, seed))]
            if any(inputs[i].ndim >= 2 for i in idx):
                variants.append(("transposed", _transposed_view))
            strided_inputs = None
            for vname, make_view in variants:
                any_case = True
                view_inputs = list(inputs)
                for i in idx:
                    if vname == "transposed" and inputs[i].ndim < 2:
                        continue
                    view_inputs[i] = make_view(inputs[i])
                if vname == "strided":
                    strided_inputs = view_inputs
                try:
                    out = _run_fn(fn, view_inputs)
                    cmp = compare_outputs(out, ref, task.atol, task.rtol)
                    case = {"workload": w.name, "variant": vname, "passed": _ok(cmp), **_brief(cmp)}
                except Exception as exc:  # noqa: BLE001
                    case = {"workload": w.name, "variant": vname, "passed": False, "error": _exc_summary(exc)}
                details["cases"].append(case)
            # Informational timing: contiguous vs strided input.
            if strided_inputs is not None and all(c["passed"] for c in details["cases"] if c["workload"] == w.name):
                with gpu_benchmark_lock():
                    _run_fn(fn, inputs)
                    _run_fn(fn, strided_inputs)  # warm-up
                    t_c = _median_time(fn, inputs, timing_iters)
                    t_s = _median_time(fn, strided_inputs, timing_iters)
                ratio = t_s / t_c if t_c > 0 else math.inf
                details["timing"].append(
                    {"workload": w.name, "contiguous_s": t_c, "strided_s": t_s, "strided_slowdown": ratio}
                )
    except Exception as exc:  # noqa: BLE001
        return _failed_from_exc(gate, exc, details)
    if not any_case:
        return _skipped(gate, "no array inputs with ndim >= 1")
    if details["timing"]:
        ratio = max(t["strided_slowdown"] for t in details["timing"])
        details["strided_slowdown"] = ratio
        details["contiguous_copy_overhead"] = bool(ratio > 1.5)
    failed = [c for c in details["cases"] if not c["passed"]]
    passed = not failed
    msg = "strided and transposed views match" if passed else (
        f"{len(failed)} view case(s) failed: " + ", ".join(f"{c['workload']}/{c['variant']}" for c in failed)
    )
    return GateResult(gate=gate, passed=passed, details=details, message=msg)


# ---------------------------------------------------------------------------
# Gate 3: canary guard regions
# ---------------------------------------------------------------------------


def _sentinel_for(dtype: Any) -> float:
    mx = _mx()
    if dtype == mx.float32:
        return 3.0e38
    return float(mx.finfo(dtype).max)


def _canary_view(x: Any, pad: int, fill: float):
    """Embed x in a flat backing buffer with `pad` guard elements on both sides."""
    mx = _mx()
    guard = mx.full((pad,), fill, dtype=x.dtype)
    backing = mx.concatenate([guard, x.reshape(-1), guard])
    mx.eval(backing)
    view = backing[pad : pad + x.size].reshape(x.shape)
    return backing, view


def _guard_intact(backing: Any, pad: int, n: int, fill: float) -> bool:
    import numpy as np

    arr = _to_np32(backing)
    guards = np.concatenate([arr[:pad], arr[pad + n :]])
    if math.isnan(fill):
        return bool(np.all(np.isnan(guards)))
    return bool(np.all(guards == np.float32(fill)))


def gate_canary(
    task: KernelTask,
    seed: int = 0,
    workloads: Iterable[str | WorkloadSpec] | None = None,
    pad: int = 64,
    fn_under_test: Callable[..., Any] | None = None,
) -> GateResult:
    """Detect out-of-bounds reads (canary bleeds into output) and writes (guard modified)."""
    gate = "canary"
    if not _has_mlx():
        return _skipped(gate, "MLX is not installed")
    fn = fn_under_test or task.candidate_fn
    details: dict[str, Any] = {"cases": [], "pad": pad}
    any_case = False
    try:
        for w in _select_workloads(task, workloads, include_holdout=False):
            inputs = task.make_inputs(w.params, seed)
            ref = _run_reference(task, inputs)
            idx = [i for i, x in enumerate(inputs) if _is_float(x) and x.ndim >= 1]
            if not idx:
                continue
            any_case = True
            for fill_name in ("nan", "sentinel"):
                view_inputs = list(inputs)
                backings = []
                for i in idx:
                    fill = math.nan if fill_name == "nan" else _sentinel_for(inputs[i].dtype)
                    backing, view = _canary_view(inputs[i], pad, fill)
                    view_inputs[i] = view
                    backings.append((i, backing, fill))
                case: dict[str, Any] = {"workload": w.name, "fill": fill_name}
                try:
                    out = _run_fn(fn, view_inputs)
                    cmp = compare_outputs(out, ref, task.atol, task.rtol)
                    intact = [
                        _guard_intact(b, pad, int(inputs[i].size), fill) for i, b, fill in backings
                    ]
                    case.update(_brief(cmp))
                    case["guard_intact"] = all(intact)
                    case["out_of_bounds_read_suspected"] = bool(cmp["nan_mismatch"] or cmp["inf_mismatch"])
                    case["passed"] = _ok(cmp) and all(intact)
                except Exception as exc:  # noqa: BLE001
                    case.update(passed=False, error=_exc_summary(exc))
                details["cases"].append(case)
    except Exception as exc:  # noqa: BLE001
        return _failed_from_exc(gate, exc, details)
    if not any_case:
        return _skipped(gate, "no float array inputs")
    failed = [c for c in details["cases"] if not c["passed"]]
    passed = not failed
    msg = "guard regions untouched and not read" if passed else (
        f"{len(failed)} canary case(s) failed: " + ", ".join(f"{c['workload']}/{c['fill']}" for c in failed)
    )
    return GateResult(gate=gate, passed=passed, details=details, message=msg)


# ---------------------------------------------------------------------------
# Gate 4: special values
# ---------------------------------------------------------------------------


def _default_special_cases(task: KernelTask, params: Any, seed: int) -> list[tuple[str, tuple[Any, ...]]]:
    import numpy as np

    mx = _mx()
    inputs = task.make_inputs(params, seed)
    fidx = [i for i, x in enumerate(inputs) if _is_float(x)]
    cases: list[tuple[str, tuple[Any, ...]]] = []
    if not fidx:
        return cases
    zeroed = list(inputs)
    for i in fidx:
        zeroed[i] = mx.zeros_like(inputs[i])
    cases.append(("zeros", tuple(zeroed)))
    for scale in (100.0, 1000.0):
        scaled = list(inputs)
        fits = True
        for i in fidx:
            x = inputs[i]
            amax = float(mx.max(mx.abs(x.astype(mx.float32))).item()) if x.size else 0.0
            if amax * scale >= float(mx.finfo(x.dtype).max):
                fits = False
                break
            scaled[i] = (x.astype(mx.float32) * scale).astype(x.dtype)
        if fits:
            cases.append((f"x{int(scale)}", tuple(scaled)))
    if task.metadata.get("supports_neg_inf_mask"):
        mi = int(task.metadata.get("mask_arg_index", 0))
        m = inputs[mi]
        if _is_float(m) and m.ndim >= 1 and m.shape[-1] >= 2:
            arr = _to_np32(m)
            arr[..., 1::3] = -np.inf  # column 0 stays finite so no row is fully masked
            masked = list(inputs)
            masked[mi] = mx.array(arr).astype(m.dtype)
            cases.append(("neg_inf_mask", tuple(masked)))
    return cases


def gate_special_values(
    task: KernelTask,
    seed: int = 0,
    workloads: Iterable[str | WorkloadSpec] | None = None,
    fn_under_test: Callable[..., Any] | None = None,
) -> GateResult:
    """Zeros, x100 / x1e3 magnitudes and -inf masks: finite where the reference is finite."""
    import numpy as np

    gate = "special_values"
    if not _has_mlx():
        return _skipped(gate, "MLX is not installed")
    fn = fn_under_test or task.candidate_fn
    scale = float(task.metadata.get("special_atol_scale", 10))
    tol_base = task.atol * scale
    maker = task.metadata.get("make_special_inputs")
    details: dict[str, Any] = {"cases": [], "tolerance_scale": scale}
    try:
        for w in _select_workloads(task, workloads, include_holdout=False):
            cases = maker(w.params, seed) if maker else _default_special_cases(task, w.params, seed)
            for label, inputs in cases:
                case: dict[str, Any] = {"workload": w.name, "case": label}
                try:
                    ref = _run_reference(task, inputs)
                    out = _run_fn(fn, inputs)
                    outs, refs = _as_list(out), _as_list(ref)
                    ok = len(outs) == len(refs)
                    worst_err, worst_tol, nonfinite = 0.0, 0.0, 0
                    nan_mismatch = False
                    inf_mismatch = False
                    for o, r in zip(outs, refs):
                        a, b = _to_np32(o), _to_np32(r)
                        if a.shape != b.shape:
                            ok = False
                            case["shape_mismatch"] = True
                            continue
                        a_nan, b_nan = np.isnan(a), np.isnan(b)
                        if not np.array_equal(a_nan, b_nan):
                            nan_mismatch = True
                        b_inf = np.isinf(b)
                        if b_inf.any() and not np.array_equal(a[b_inf], b[b_inf]):
                            inf_mismatch = True
                        rf = np.isfinite(b)
                        bad = rf & ~np.isfinite(a)
                        nonfinite += int(bad.sum())
                        ref_scale = float(np.abs(b[rf]).max()) if rf.any() else 0.0
                        tol = tol_base * max(1.0, ref_scale)
                        good = rf & np.isfinite(a)
                        err = float(np.abs(a[good].astype(np.float64) - b[good]).max()) if good.any() else 0.0
                        worst_err, worst_tol = max(worst_err, err), max(worst_tol, tol)
                        if bad.any() or nan_mismatch or inf_mismatch or err > tol:
                            ok = False
                    case.update(
                        passed=ok,
                        max_abs_err=worst_err,
                        tolerance=worst_tol,
                        nonfinite_where_ref_finite=nonfinite,
                        nan_mismatch=nan_mismatch,
                        inf_mismatch=inf_mismatch,
                    )
                except Exception as exc:  # noqa: BLE001
                    case.update(passed=False, error=_exc_summary(exc))
                details["cases"].append(case)
    except Exception as exc:  # noqa: BLE001
        return _failed_from_exc(gate, exc, details)
    if not details["cases"]:
        return _skipped(gate, "no special-value cases (no float inputs)")
    failed = [c for c in details["cases"] if not c["passed"]]
    passed = not failed
    msg = "special values handled" if passed else (
        f"{len(failed)} case(s) failed: " + ", ".join(f"{c['workload']}/{c['case']}" for c in failed)
    )
    return GateResult(gate=gate, passed=passed, details=details, message=msg)


# ---------------------------------------------------------------------------
# Gate 5: determinism
# ---------------------------------------------------------------------------


def _bytes_of(outs: list[Any]) -> bytes:
    import numpy as np

    mx = _mx()
    chunks = []
    for o in outs:
        if _is_mx_array(o):
            y = o.astype(mx.float32) if o.dtype == mx.bfloat16 else o
            mx.eval(y)
            a = np.array(y, copy=True)
        else:
            a = np.asarray(o)
        chunks.append(np.ascontiguousarray(a).view(np.uint8).tobytes())
    return b"\x00".join(chunks)


def gate_determinism(
    task: KernelTask,
    seed: int = 0,
    workloads: Iterable[str | WorkloadSpec] | None = None,
    repeats: int = 5,
    fn_under_test: Callable[..., Any] | None = None,
) -> GateResult:
    """Repeated runs on identical inputs must produce bitwise-identical outputs."""
    gate = "determinism"
    if not _has_mlx():
        return _skipped(gate, "MLX is not installed")
    fn = fn_under_test or task.candidate_fn
    details: dict[str, Any] = {"cases": [], "repeats": repeats}
    try:
        for w in _select_workloads(task, workloads, include_holdout=False):
            inputs = task.make_inputs(w.params, seed)
            _eval(list(inputs))
            case: dict[str, Any] = {"workload": w.name}
            try:
                seen = {_bytes_of(_run_fn(fn, inputs)) for _ in range(repeats)}
                case.update(distinct_outputs=len(seen), passed=len(seen) == 1)
            except Exception as exc:  # noqa: BLE001
                case.update(passed=False, error=_exc_summary(exc))
            details["cases"].append(case)
    except Exception as exc:  # noqa: BLE001
        return _failed_from_exc(gate, exc, details)
    failed = [c for c in details["cases"] if not c["passed"]]
    details["distinct_outputs"] = max((c.get("distinct_outputs", 0) for c in details["cases"]), default=0)
    passed = not failed
    msg = "bitwise deterministic" if passed else (
        f"non-deterministic on: " + ", ".join(c["workload"] for c in failed)
    )
    return GateResult(gate=gate, passed=passed, details=details, message=msg)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def verify_task(
    task: KernelTask,
    seeds: Sequence[int] = (0, 1, 2),
    gates: Iterable[str] | None = None,
    workloads: Iterable[str | WorkloadSpec] | None = None,
    fn: str | Callable[..., Any] = "candidate",
) -> VerifyReport:
    """Run the selected gates (default: all five) on the chosen implementation."""
    names = list(gates) if gates is not None else list(GATE_NAMES)
    unknown = [g for g in names if g not in GATE_NAMES]
    if unknown:
        raise ValueError(f"unknown gate(s) {unknown}; choose from {GATE_NAMES}")
    under_test = _select_fn(task, fn)
    wl = list(workloads) if workloads is not None else None
    seed0 = seeds[0] if seeds else 0
    results: list[GateResult] = []
    for g in names:
        try:
            if g == "accuracy":
                r = gate_accuracy(task, seeds=seeds, workloads=wl, fn_under_test=under_test)
            elif g == "strided":
                r = gate_strided(task, seed=seed0, workloads=wl, fn_under_test=under_test)
            elif g == "canary":
                r = gate_canary(task, seed=seed0, workloads=wl, fn_under_test=under_test)
            elif g == "special_values":
                r = gate_special_values(task, seed=seed0, workloads=wl, fn_under_test=under_test)
            else:
                r = gate_determinism(task, seed=seed0, workloads=wl, fn_under_test=under_test)
        except Exception as exc:  # noqa: BLE001 - verify_task never crashes on a gate
            r = _failed_from_exc(g, exc, {})
        results.append(r)
    ran = [r for r in results if not r.skipped]
    passed = bool(ran) and all(r.passed for r in ran)
    return VerifyReport(task=task.name, passed=passed, gates=results)
