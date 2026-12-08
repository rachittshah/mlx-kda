"""Profile a KernelTask: reference, compiled reference, baseline and candidate under one GPU lock.

For every workload it records SLC-warm and DRAM-cold latency, roofline numbers,
grid occupancy, pipeline register limits (via the native Metal shim) and
diagnosis tags.
"""

from __future__ import annotations

import importlib.util
import math
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from mlx_kda.contract import DispatchConfig, KernelTask
from mlx_kda.diagnose import diagnose, tag_names
from mlx_kda.hardware import HardwareProfile, detect_hardware
from mlx_kda.lock import gpu_benchmark_lock
from mlx_kda.roofline import (
    build_cold_ring,
    input_nbytes,
    is_array,
    measure_warm_cold,
    occupancy,
    roofline_metrics,
    time_fn,
)

IMPLS = ("reference", "compiled_reference", "baseline", "candidate")

_MLX_DTYPE_TO_MSL = {
    "float32": "float", "float16": "half", "bfloat16": "bfloat16_t",
    "int32": "int", "uint32": "uint", "int64": "int64_t", "uint64": "uint64_t",
    "int16": "short", "uint16": "ushort", "int8": "int8_t", "uint8": "uint8_t", "bool": "bool",
}
_MSL_KEYWORDS = {
    "if", "for", "while", "return", "float", "half", "int", "uint", "bool", "float2", "float3", "float4",
    "half2", "half4", "uint2", "uint3", "metal", "threadgroup", "device", "constant", "thread", "auto",
    "static_cast", "reinterpret_cast", "const", "sizeof",
}


def load_task(path: str | Path) -> KernelTask:
    """Import `get_task()` from a task directory (containing task.py) or a task.py file."""
    p = Path(path)
    file = p / "task.py" if p.is_dir() else p
    if not file.is_file():
        raise FileNotFoundError(f"no task.py found at {path}")
    mod_name = f"mlx_kda_task_{abs(hash(str(file.resolve())))}"
    spec = importlib.util.spec_from_file_location(mod_name, file)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {file}")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(file.parent))
    try:
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
    finally:
        try:
            sys.path.remove(str(file.parent))
        except ValueError:
            pass
    if not hasattr(module, "get_task"):
        raise AttributeError(f"{file} does not define get_task()")
    task = module.get_task()
    if not isinstance(task, KernelTask):
        raise TypeError(f"get_task() in {file} returned {type(task).__name__}, expected KernelTask")
    return task


def msl_type(dtype: Any) -> str:
    name = str(dtype).replace("mlx.core.", "")
    return _MLX_DTYPE_TO_MSL.get(name, "float")


def infer_body_io(body: str) -> tuple[list[str], list[str]]:
    """Guess input and output buffer names from an `mx.fast.metal_kernel` body.

    Identifiers used with `[` that are not declared in the body are buffers;
    the ones assigned to (`name[...] =`, `+=`, atomic stores) are outputs.
    Shape/stride helpers (`x_shape`, `x_strides`, `x_ndim`) are left to the wrapper.
    """
    declared = set(re.findall(r"\b(?:float|half|int|uint|bool|auto|bfloat16_t|T|[a-z]+[234])\s+(\w+)\s*(?:\[|=|;)", body))
    declared |= set(re.findall(r"threadgroup\s+\w+\s+(\w+)\s*\[", body))
    used: list[str] = []
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\[", body):
        name = m.group(1)
        if name in declared or name in _MSL_KEYWORDS or name.endswith(("_shape", "_strides")):
            continue
        if name not in used:
            used.append(name)
    outputs = [n for n in used if re.search(rf"\b{re.escape(n)}\s*\[[^\]]*\]\s*(?:[+\-*/]?=)(?!=)", body)
               or re.search(rf"atomic_\w+\(\s*&\s*{re.escape(n)}\b", body)]
    inputs = [n for n in used if n not in outputs]
    return inputs, outputs


def introspect_dispatch(cfg: DispatchConfig, inputs: Sequence[Any] = ()) -> dict[str, Any] | None:
    """Compile the dispatch's MSL with the native shim and return pipeline limits (or None off-Metal)."""
    try:
        from mlx_kda import native
    except Exception:
        return None
    if not native.metal_available():
        return None
    try:
        if cfg.is_body_only:
            in_names, out_names = infer_body_io(cfg.msl_source)
            arrays = [x for x in inputs if is_array(x)]
            in_types = [msl_type(arrays[i].dtype) if i < len(arrays) and len(arrays) == len(in_names) else
                        (msl_type(arrays[0].dtype) if arrays else "float") for i in range(len(in_names))]
            out_type = msl_type(arrays[0].dtype) if arrays else "float"
            full, fn_name = native.wrap_mlx_body_to_msl(
                cfg, inputs=list(zip(in_names, in_types)), outputs=[(n, out_type) for n in out_names],
            )
        else:
            full, fn_name = native.wrap_mlx_body_to_msl(cfg)
        info = native.introspect_pipeline(full, fn_name)
        info["fn_name"] = fn_name
        return info
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def mlx_dispatch_floor_us(iters: int = 200) -> float | None:
    """Median latency of a trivial one-element MLX op: the per-dispatch floor seen by `time_fn`."""
    try:
        import mlx.core as mx
    except Exception:
        return None
    x = mx.zeros((1,), dtype=mx.float32)
    mx.eval(x)
    stats = time_fn(lambda a: a + 1, [(x,)], iters=iters, warmup=20)
    return stats.median_us


def make_strided(inputs: Sequence[Any]) -> tuple[Any, ...]:
    """Same values, non-contiguous: each array with ndim>=1 becomes a `[..., ::2]` view of a 2x buffer."""
    import mlx.core as mx

    out = []
    for x in inputs:
        if is_array(x) and x.ndim >= 1 and x.size > 0:
            big = mx.stack([x, mx.zeros_like(x)], axis=-1).reshape(*x.shape[:-1], 2 * x.shape[-1])
            mx.eval(big)
            out.append(big[..., ::2])
        else:
            out.append(x)
    return tuple(out)


def _impl_fns(task: KernelTask, impls: Sequence[str]) -> dict[str, Callable[..., Any]]:
    import mlx.core as mx

    fns: dict[str, Callable[..., Any]] = {}
    for name in impls:
        if name == "reference":
            fns[name] = task.reference_fn
        elif name == "compiled_reference":
            fns[name] = mx.compile(task.reference_fn)
        elif name == "baseline":
            fns[name] = task.baseline_fn
        elif name == "candidate":
            fns[name] = task.candidate_fn
        else:
            raise ValueError(f"unknown impl {name!r}; expected one of {IMPLS}")
    return fns


def _dispatch_for(task: KernelTask, impl: str, params: Mapping[str, Any]) -> DispatchConfig | None:
    getter = {"baseline": task.baseline_dispatch, "candidate": task.candidate_dispatch}.get(impl)
    if getter is None:
        return None
    try:
        return getter(params)
    except Exception:
        return None


def _jsonable(x: Any) -> Any:
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def profile_task(
    task: KernelTask,
    workload_names: Sequence[str] | None = None,
    impls: Sequence[str] = IMPLS,
    iters: int = 50,
    warmup: int = 5,
    seed: int = 0,
    cold: bool = True,
    measure_strided: bool = True,
    introspect: bool = True,
    hardware: HardwareProfile | None = None,
    dtype_for_peak: str | None = None,
) -> dict[str, Any]:
    """Profile every implementation of `task` on the selected workloads.

    Returns a JSON-safe dict: `{task, hardware, dispatch_floor_us, workloads: [...]}`
    where each workload lists per-implementation warm/cold latency, roofline,
    occupancy, diagnosis tags, and speedups of the candidate over the baseline.
    """
    import mlx.core as mx

    hw = hardware or detect_hardware()
    gpu_cores = hw.gpu_cores
    ring_bytes = hw.cold_ring_bytes
    working_set = hw.gpu_info.get("recommended_max_working_set_size")
    selected = [w for w in task.workloads if workload_names is None or w.name in set(workload_names)]
    if workload_names and not selected:
        raise ValueError(f"no workloads named {list(workload_names)}; have {[w.name for w in task.workloads]}")
    fns = _impl_fns(task, impls)

    result: dict[str, Any] = {
        "task": task.name,
        "title": task.title,
        "category": task.category,
        "upstream_source": task.upstream_source,
        "created_unix": time.time(),
        "platform": platform.platform(),
        "hardware": {
            "backend": hw.backend,
            "name": hw.spec.name if hw.spec else hw.gpu_info.get("name"),
            "architecture": hw.gpu_info.get("architecture"),
            "gpu_cores": gpu_cores,
            "peak_dram_gbps": hw.peak_gbps,
            "peak_fp32_tflops": hw.peak_tflops("float32"),
            "slc_bytes": hw.slc_bytes,
            "cold_ring_bytes": ring_bytes,
            "power": hw.gpu_info.get("power"),
        },
        "settings": {"iters": iters, "warmup": warmup, "seed": seed, "cold": cold,
                     "timing": "pipelined (per-dispatch cost, batch-amortized); *_sync = round trip"},
        "warnings": [],
        "workloads": [],
    }
    power = hw.gpu_info.get("power") or {}
    if power.get("low_power_mode"):
        result["warnings"].append("LOW_POWER_MODE: macOS Low Power Mode is on; GPU clocks and DRAM bandwidth are capped.")
    if power.get("power_source") and "AC" not in str(power.get("power_source")):
        result["warnings"].append(f"ON_BATTERY: running on {power['power_source']}; results may be throttled.")

    with gpu_benchmark_lock():
        floor = mlx_dispatch_floor_us()
        result["dispatch_floor_us"] = floor
        try:
            from mlx_kda import native

            result["gpu_command_overhead"] = native.measure_gpu_command_overhead_us(100)
        except Exception as exc:
            result["gpu_command_overhead"] = {"ok": False, "error": str(exc)}

        for w in selected:
            params = dict(w.params)
            inputs = task.make_inputs(params, seed)
            arrays = [x for x in inputs if is_array(x)]
            mx.eval(arrays)
            n_bytes = int(task.estimate_bytes(params))
            n_flops = int(task.estimate_flops(params))
            dt = dtype_for_peak or (str(arrays[0].dtype).replace("mlx.core.", "") if arrays else "float32")
            peak_tf = hw.peak_tflops(dt)
            ring = build_cold_ring(inputs, ring_bytes, working_set) if cold else None
            wl: dict[str, Any] = {
                "name": w.name,
                "params": params,
                "is_holdout": w.is_holdout,
                "input_bytes": input_nbytes(inputs),
                "estimated_bytes": n_bytes,
                "estimated_flops": n_flops,
                "ring_copies": len(ring) if ring else 0,
                "impls": {},
            }
            for impl, fn in fns.items():
                entry: dict[str, Any] = {}
                try:
                    lat = measure_warm_cold(fn, inputs, ring_bytes, iters=iters, warmup=warmup,
                                            working_set_bytes=working_set, cold=cold, ring=ring)
                except Exception as exc:
                    wl["impls"][impl] = {"error": f"{type(exc).__name__}: {exc}"}
                    continue
                entry["warm"] = lat["warm"]
                entry["cold"] = lat["cold"]
                entry["warm_sync"] = lat.get("warm_sync")
                entry["cold_sync"] = lat.get("cold_sync")
                entry["warm_roofline"] = roofline_metrics(n_bytes, n_flops, lat["warm"]["median_us"], hw.peak_gbps, peak_tf)
                entry["cold_roofline"] = (roofline_metrics(n_bytes, n_flops, lat["cold"]["median_us"], hw.peak_gbps, peak_tf)
                                          if lat["cold"] else None)
                cfg = _dispatch_for(task, impl, params)
                pipe = introspect_dispatch(cfg, inputs) if (cfg is not None and introspect) else None
                entry["pipeline"] = pipe
                entry["occupancy"] = occupancy(cfg, gpu_cores, pipe)
                slowdown = None
                if measure_strided and impl == "candidate" and any(x.ndim >= 1 and x.size > 0 for x in arrays):
                    try:
                        strided = make_strided(inputs)
                        s = time_fn(fn, [strided], iters=max(10, iters // 2), warmup=warmup)
                        slowdown = s.median_us / lat["warm"]["median_us"]
                        entry["strided_warm"] = s.to_dict()
                    except Exception as exc:
                        entry["strided_warm"] = {"error": f"{type(exc).__name__}: {exc}"}
                entry["strided_slowdown"] = slowdown
                diags = diagnose(
                    warm=lat["warm"], cold=lat["cold"],
                    warm_roofline=entry["warm_roofline"], cold_roofline=entry["cold_roofline"],
                    occupancy=entry["occupancy"], peak_gbps=hw.peak_gbps,
                    strided_slowdown=slowdown, dispatch_floor_us=floor,
                )
                entry["diagnosis"] = [d.to_dict() for d in diags]
                entry["tags"] = tag_names(diags)
                wl["impls"][impl] = entry
            wl["speedups"] = _speedups(wl["impls"])
            result["workloads"].append(wl)
            del ring
    return _jsonable(result)


def _speedups(impls: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    cand = impls.get("candidate") or {}
    for other in ("baseline", "reference", "compiled_reference"):
        o = impls.get(other) or {}
        for regime in ("warm", "cold"):
            a = (cand.get(regime) or {}).get("median_us")
            b = (o.get(regime) or {}).get("median_us")
            if a and b:
                out[f"candidate_vs_{other}_{regime}"] = b / a
    return out
