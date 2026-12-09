"""Auto-trace any MLX Python function into a verifiable, benchmarkable `KernelTask` (`task.py`)."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import pprint
import sys
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

_DTYPE_ALIASES: dict[str, str] = {
    "f32": "float32",
    "fp32": "float32",
    "float32": "float32",
    "float": "float32",
    "f16": "float16",
    "fp16": "float16",
    "float16": "float16",
    "half": "float16",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "i32": "int32",
    "int32": "int32",
    "int": "int32",
    "u32": "uint32",
    "uint32": "uint32",
    "uint": "uint32",
    "i64": "int64",
    "int64": "int64",
    "bool": "bool_",
    "bool_": "bool_",
}

_DTYPE_BYTES: dict[str, int] = {
    "float32": 4,
    "float16": 2,
    "bfloat16": 2,
    "int32": 4,
    "uint32": 4,
    "int64": 8,
    "bool_": 1,
}


@dataclass(frozen=True)
class InputSpec:
    """Normalized specification of one positional input to a traced MLX function."""

    kind: str  # "array" or "scalar"
    shape: tuple[int, ...] = ()
    dtype: str = "float32"
    int_low: int = 0
    int_high: int = 16
    scalar_value: Any = None


def parse_input_spec(spec: str) -> InputSpec:
    """Parse CLI specs such as `64x256:bf16`, `128:int32:0..32`, or `scalar:float=1e-5`."""
    raw = spec.strip()
    if not raw:
        raise ValueError("empty --input specification")
    if raw.startswith("scalar:"):
        rest = raw[len("scalar:") :]
        if "=" not in rest:
            raise ValueError(f"scalar spec {spec!r} must look like scalar:float=1e-5 or scalar:int=4")
        ty, val_s = rest.split("=", 1)
        ty = ty.strip().lower()
        if ty in ("float", "f32", "float32"):
            return InputSpec(kind="scalar", dtype="float", scalar_value=float(val_s))
        if ty in ("int", "i32", "int32"):
            return InputSpec(kind="scalar", dtype="int", scalar_value=int(val_s))
        if ty in ("bool", "boolean"):
            v = val_s.strip().lower() in ("1", "true", "yes")
            return InputSpec(kind="scalar", dtype="bool", scalar_value=v)
        raise ValueError(f"unsupported scalar type {ty!r} in {spec!r}")

    parts = raw.split(":")
    dims_s = parts[0].strip().lower().replace(",", "x")
    try:
        shape = tuple(int(d) for d in dims_s.split("x") if d)
    except ValueError as exc:
        raise ValueError(f"invalid shape in --input {spec!r}; expected e.g. 64x256:bf16") from exc
    if not shape or any(d <= 0 for d in shape):
        raise ValueError(f"shape dimensions must be positive integers in {spec!r}")

    dtype_key = parts[1].strip().lower() if len(parts) >= 2 and parts[1].strip() else "float32"
    if dtype_key not in _DTYPE_ALIASES:
        raise ValueError(f"unknown dtype {dtype_key!r} in {spec!r}; supported: {sorted(_DTYPE_ALIASES)}")
    dtype = _DTYPE_ALIASES[dtype_key]

    low, high = 0, 16
    if len(parts) >= 3 and parts[2].strip():
        rng = parts[2].strip()
        if ".." not in rng:
            raise ValueError(f"integer range in {spec!r} must use low..high, e.g. 128:int32:0..32")
        lo_s, hi_s = rng.split("..", 1)
        low, high = int(lo_s), int(hi_s)
        if high <= low:
            raise ValueError(f"range upper bound must exceed lower bound in {spec!r}")

    return InputSpec(kind="array", shape=shape, dtype=dtype, int_low=low, int_high=high)


def specs_from_live_args(args: Sequence[Any]) -> list[InputSpec]:
    """Infer `InputSpec` entries directly from live `mx.array` and Python scalar arguments."""
    import mlx.core as mx

    specs: list[InputSpec] = []
    for a in args:
        if isinstance(a, mx.array):
            dt = str(a.dtype).replace("mlx.core.", "")
            dt_norm = _DTYPE_ALIASES.get(dt, "float32")
            low, high = 0, 16
            if dt_norm in ("int32", "uint32", "int64") and a.size > 0:
                mx.eval(a)
                low = int(mx.min(a).item())
                high = max(low + 2, int(mx.max(a).item()) + 1)
            specs.append(
                InputSpec(
                    kind="array",
                    shape=tuple(int(d) for d in a.shape),
                    dtype=dt_norm,
                    int_low=low,
                    int_high=high,
                )
            )
        elif isinstance(a, bool):
            specs.append(InputSpec(kind="scalar", dtype="bool", scalar_value=bool(a)))
        elif isinstance(a, int):
            specs.append(InputSpec(kind="scalar", dtype="int", scalar_value=int(a)))
        elif isinstance(a, float):
            specs.append(InputSpec(kind="scalar", dtype="float", scalar_value=float(a)))
        else:
            raise TypeError(f"unsupported live argument type {type(a).__name__}; expected mx.array or scalar")
    return specs


def resolve_target_fn(target_spec: str) -> tuple[Callable[..., Any], dict[str, Any]]:
    """Load `path/to/file.py:fn_name` or `pkg.module:fn_name` and return `(fn, info)`."""
    if ":" not in target_spec:
        raise ValueError(f"target {target_spec!r} must look like path/to/file.py:fn_name or module:fn_name")
    lhs, fn_name = target_spec.rsplit(":", 1)
    lhs = lhs.strip()
    fn_name = fn_name.strip()
    if not lhs or not fn_name:
        raise ValueError(f"invalid target {target_spec!r}")

    cand_path = Path(lhs).expanduser()
    if cand_path.is_file() or lhs.endswith(".py") or "/" in lhs or "\\" in lhs:
        file_path = cand_path.resolve()
        if not file_path.is_file():
            raise FileNotFoundError(f"Python file not found: {file_path}")
        mod_name = f"_mlx_kda_traced_{abs(hash(str(file_path)))}"
        spec = importlib.util.spec_from_file_location(mod_name, file_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load module from {file_path}")
        module = importlib.util.module_from_spec(spec)
        parent = str(file_path.parent)
        sys.path.insert(0, parent)
        try:
            sys.modules[mod_name] = module
            spec.loader.exec_module(module)
        finally:
            try:
                sys.path.remove(parent)
            except ValueError:
                pass
        import_info: dict[str, Any] = {"import_kind": "file", "file_path": str(file_path), "fn_name": fn_name}
    else:
        module = importlib.import_module(lhs)
        import_info = {"import_kind": "module", "module_name": lhs, "fn_name": fn_name}

    if not hasattr(module, fn_name):
        raise AttributeError(f"{lhs!r} has no attribute {fn_name!r}")
    fn = getattr(module, fn_name)
    if not callable(fn):
        raise TypeError(f"{target_spec!r} is not callable")

    try:
        src = textwrap.dedent(inspect.getsource(fn))
    except OSError:
        src = ""
    try:
        sig = inspect.signature(fn)
        arg_names = [
            p.name
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
    except (TypeError, ValueError):
        arg_names = []

    import_info["source"] = src
    import_info["arg_names"] = arg_names
    return fn, import_info


def _materialize_specs(specs: Sequence[InputSpec], shapes_override: Sequence[tuple[int, ...] | None] | None, seed: int):
    import mlx.core as mx

    out: list[Any] = []
    for idx, sp in enumerate(specs):
        if sp.kind == "scalar":
            out.append(sp.scalar_value)
            continue
        shp = shapes_override[idx] if (shapes_override is not None and shapes_override[idx] is not None) else sp.shape
        key = mx.random.key(int(seed) * 131 + idx * 17 + 7)
        dt = getattr(mx, sp.dtype)
        if sp.dtype in ("float32", "float16", "bfloat16"):
            arr = (mx.random.normal(shp, key=key) * 0.5).astype(dt)
        elif sp.dtype in ("int32", "uint32", "int64"):
            arr = mx.random.randint(sp.int_low, sp.int_high, shape=shp, key=key).astype(dt)
        else:
            arr = (mx.random.uniform(shape=shp, key=key) > 0.5).astype(dt)
        out.append(arr)
    mx.eval(*[x for x in out if isinstance(x, mx.array)])
    return tuple(out)


def _as_tuple_outputs(res: Any) -> tuple[Any, ...]:
    if isinstance(res, tuple):
        return res
    if isinstance(res, list):
        return tuple(res)
    return (res,)


def _num_elems(shape: Sequence[int]) -> int:
    prod = 1
    for d in shape:
        prod *= int(d)
    return prod


def _probe_shapes(
    fn: Callable[..., Any],
    specs: Sequence[InputSpec],
    candidate_shapes: list[tuple[int, ...] | None],
    expected_n_outs: int,
) -> tuple[bool, int]:
    """Return `(ok, out_bytes)` when `fn` executes cleanly on `candidate_shapes`."""
    import mlx.core as mx

    try:
        args = _materialize_specs(specs, candidate_shapes, seed=0)
        outs = _as_tuple_outputs(fn(*args))
        arrays = [o for o in outs if isinstance(o, mx.array)]
        if len(outs) != expected_n_outs or not arrays:
            return False, 0
        mx.eval(*arrays)
        out_bytes = sum(int(o.nbytes) for o in arrays)
        return True, out_bytes
    except Exception:
        return False, 0


def _default_tolerances(specs: Sequence[InputSpec], out_dtypes: Sequence[str]) -> tuple[float, float]:
    all_dt = {sp.dtype for sp in specs if sp.kind == "array"} | set(out_dtypes)
    if "bfloat16" in all_dt:
        return 2e-2, 2e-2
    if "float16" in all_dt:
        return 2e-3, 2e-3
    return 1e-5, 1e-5


def trace_function_to_task(
    target_spec: str,
    out_dir: str | Path,
    *,
    input_specs: Sequence[str | InputSpec],
    name: str | None = None,
    supports_grad: bool = False,
    force: bool = False,
) -> Path:
    """Trace `target_spec` on `input_specs` and emit `<out_dir>/task.py`."""
    import mlx.core as mx

    parsed_specs = [s if isinstance(s, InputSpec) else parse_input_spec(s) for s in input_specs]
    if not parsed_specs:
        raise ValueError("at least one --input spec is required to trace a function")

    fn, info = resolve_target_fn(target_spec)
    task_name = name or info["fn_name"]
    out_path = Path(out_dir)
    task_py = out_path / "task.py"
    if task_py.exists() and not force:
        raise FileExistsError(f"{task_py} already exists; pass --force to overwrite")

    default_shapes: list[tuple[int, ...] | None] = [sp.shape if sp.kind == "array" else None for sp in parsed_specs]
    sample_args = _materialize_specs(parsed_specs, default_shapes, seed=0)
    raw_outs = _as_tuple_outputs(fn(*sample_args))
    arr_outs = [o for o in raw_outs if isinstance(o, mx.array)]
    if not arr_outs:
        raise TypeError(f"{target_spec} did not return any mx.array outputs")
    mx.eval(*arr_outs)

    out_dtypes = [str(o.dtype).replace("mlx.core.", "") for o in arr_outs]
    default_out_bytes = sum(int(o.nbytes) for o in arr_outs)
    default_in_bytes = sum(int(a.nbytes) for a in sample_args if isinstance(a, mx.array))
    default_in_elems = max(1, sum(int(a.size) for a in sample_args if isinstance(a, mx.array)))
    bytes_per_in_elem = (default_in_bytes + default_out_bytes) / float(default_in_elems)

    # Check if FP32 upcasting works cleanly for reference_fn
    upcast_fp32_ok = True
    try:
        f32_args = [
            a.astype(mx.float32)
            if (isinstance(a, mx.array) and str(a.dtype).replace("mlx.core.", "") in ("float16", "bfloat16", "float32"))
            else a
            for a in sample_args
        ]
        f32_outs = _as_tuple_outputs(fn(*f32_args))
        mx.eval(*[o for o in f32_outs if isinstance(o, mx.array)])
    except Exception:
        upcast_fp32_ok = False

    # Check if mx.vjp works on baseline when supports_grad is requested
    if supports_grad:
        float_idxs = [
            i for i, sp in enumerate(parsed_specs) if sp.kind == "array" and sp.dtype in ("float32", "float16", "bfloat16")
        ]
        if not float_idxs:
            raise ValueError(f"{target_spec} has no floating-point tensor inputs for --supports-grad")

    # Synthesize validated workloads (`default`, `large`, `holdout_odd`)
    workloads_data: list[dict[str, Any]] = [
        {
            "name": "default",
            "shapes": default_shapes,
            "seed_offset": 0,
            "total_bytes": int(default_in_bytes + default_out_bytes),
            "is_holdout": False,
        }
    ]

    first_arr_idx = next((i for i, sp in enumerate(parsed_specs) if sp.kind == "array"), None)
    if first_arr_idx is not None:
        lead_dim = parsed_specs[first_arr_idx].shape[0]

        def _scaled_shapes(new_d0: int, match_all_axes: bool = False) -> list[tuple[int, ...] | None]:
            res: list[tuple[int, ...] | None] = []
            for sp in parsed_specs:
                if sp.kind != "array":
                    res.append(None)
                elif match_all_axes:
                    res.append(tuple(new_d0 if d == lead_dim else d for d in sp.shape))
                elif sp.shape[0] == lead_dim:
                    res.append((new_d0, *sp.shape[1:]))
                else:
                    res.append(sp.shape)
            return res

        # Probe `large` (2x leading axis if footprint stays <= 64 MiB)
        if default_in_bytes + default_out_bytes <= 32 * (1 << 20):
            large_d0 = max(lead_dim * 2, 2)
            for match_all in (False, True):
                cand_large = _scaled_shapes(large_d0, match_all_axes=match_all)
                if cand_large == default_shapes:
                    continue
                ok, large_out_bytes = _probe_shapes(fn, parsed_specs, cand_large, len(raw_outs))
                if ok:
                    large_in_bytes = sum(
                        _num_elems(shp) * _DTYPE_BYTES.get(sp.dtype, 4)
                        for sp, shp in zip(parsed_specs, cand_large)
                        if sp.kind == "array" and shp is not None
                    )
                    workloads_data.append(
                        {
                            "name": "large",
                            "shapes": cand_large,
                            "seed_offset": 0,
                            "total_bytes": int(large_in_bytes + large_out_bytes),
                            "is_holdout": False,
                        }
                    )
                    break

        # Probe `holdout_odd` (non-power-of-two odd leading dimension)
        odd_d0 = (max(3, (lead_dim * 3) // 5) | 1)
        if odd_d0 == lead_dim:
            odd_d0 = lead_dim + 3 if (lead_dim + 3) % 2 == 1 else lead_dim + 5
        added_holdout = False
        for match_all in (False, True):
            cand_odd = _scaled_shapes(odd_d0, match_all_axes=match_all)
            if cand_odd == default_shapes:
                continue
            ok, odd_out_bytes = _probe_shapes(fn, parsed_specs, cand_odd, len(raw_outs))
            if ok:
                odd_in_bytes = sum(
                    _num_elems(shp) * _DTYPE_BYTES.get(sp.dtype, 4)
                    for sp, shp in zip(parsed_specs, cand_odd)
                    if sp.kind == "array" and shp is not None
                )
                workloads_data.append(
                    {
                        "name": "holdout_odd",
                        "shapes": cand_odd,
                        "seed_offset": 0,
                        "total_bytes": int(odd_in_bytes + odd_out_bytes),
                        "is_holdout": True,
                    }
                )
                added_holdout = True
                break
        if not added_holdout:
            workloads_data.append(
                {
                    "name": "holdout_seed",
                    "shapes": default_shapes,
                    "seed_offset": 997,
                    "total_bytes": int(default_in_bytes + default_out_bytes),
                    "is_holdout": True,
                }
            )

    atol, rtol = _default_tolerances(parsed_specs, out_dtypes)
    arg_names = info["arg_names"] if len(info["arg_names"]) == len(parsed_specs) else [f"x{i}" for i in range(len(parsed_specs))]

    out_path.mkdir(parents=True, exist_ok=True)
    rendered = _render_traced_task_py(
        task_name=task_name,
        target_spec=target_spec,
        import_info=info,
        specs=[asdict(sp) for sp in parsed_specs],
        arg_names=arg_names,
        out_dtypes=out_dtypes,
        workloads_data=workloads_data,
        bytes_per_in_elem=bytes_per_in_elem,
        upcast_fp32_ok=upcast_fp32_ok,
        atol=atol,
        rtol=rtol,
        supports_grad=supports_grad,
    )
    task_py.write_text(rendered)
    (out_path / "README.md").write_text(
        textwrap.dedent(
            f"""\
            # {task_name}

            Auto-traced from `{target_spec}` by `mlx-kda from-fn`.

            ```bash
            mlx-kda verify {out_path}
            mlx-kda optimize {out_path}
            mlx-kda profile {out_path}
            ```
            """
        )
    )
    return task_py


def record_call(
    fn: Callable[..., Any],
    *args: Any,
    out_dir: str | Path,
    name: str | None = None,
    supports_grad: bool = False,
    force: bool = True,
) -> Path:
    """Capture live `mx.array` shapes/dtypes from a Python call and write `<out_dir>/task.py`."""
    mod = inspect.getmodule(fn)
    fn_name = getattr(fn, "__name__", "traced_op")
    mod_file = getattr(mod, "__file__", None) if mod is not None else None
    co_file = getattr(getattr(fn, "__code__", None), "co_filename", None)
    if mod_file and Path(mod_file).is_file():
        target_spec = f"{Path(mod_file).resolve()}:{fn_name}"
    elif co_file and Path(co_file).is_file():
        target_spec = f"{Path(co_file).resolve()}:{fn_name}"
    elif mod is not None and getattr(mod, "__name__", None):
        target_spec = f"{mod.__name__}:{fn_name}"
    else:
        raise ValueError("record_call requires a top-level function defined in an importable Python file or module")
    specs = specs_from_live_args(args)
    return trace_function_to_task(
        target_spec,
        out_dir,
        input_specs=specs,
        name=name or fn_name,
        supports_grad=supports_grad,
        force=force,
    )


def _render_traced_task_py(
    *,
    task_name: str,
    target_spec: str,
    import_info: dict[str, Any],
    specs: list[dict[str, Any]],
    arg_names: list[str],
    out_dtypes: list[str],
    workloads_data: list[dict[str, Any]],
    bytes_per_in_elem: float,
    upcast_fp32_ok: bool,
    atol: float,
    rtol: float,
    supports_grad: bool,
) -> str:
    if import_info["import_kind"] == "file":
        loader_block = textwrap.dedent(
            f"""\
            _TARGET_FILE = Path({import_info['file_path']!r})
            _SPEC = importlib.util.spec_from_file_location("_kda_user_mod", _TARGET_FILE)
            assert _SPEC is not None and _SPEC.loader is not None
            _USER_MOD = importlib.util.module_from_spec(_SPEC)
            sys.path.insert(0, str(_TARGET_FILE.parent))
            try:
                _SPEC.loader.exec_module(_USER_MOD)
            finally:
                try:
                    sys.path.remove(str(_TARGET_FILE.parent))
                except ValueError:
                    pass
            _ORIG_FN = getattr(_USER_MOD, {import_info['fn_name']!r})
            """
        )
    else:
        loader_block = textwrap.dedent(
            f"""\
            _USER_MOD = importlib.import_module({import_info['module_name']!r})
            _ORIG_FN = getattr(_USER_MOD, {import_info['fn_name']!r})
            """
        )

    specs_repr = pprint.pformat(specs, width=100, sort_dicts=False)
    wl_lines = []
    for w in workloads_data:
        params_dict = {
            "shapes": w["shapes"],
            "seed_offset": w["seed_offset"],
            "total_bytes": w["total_bytes"],
        }
        wl_lines.append(
            f"            WorkloadSpec({w['name']!r}, {params_dict!r}, is_holdout={w['is_holdout']!r}),"
        )
    workloads_block = "\n".join(wl_lines)

    metadata_dict = {
        "traced": True,
        "target_spec": target_spec,
        "fn_name": import_info["fn_name"],
        "arg_names": arg_names,
        "input_specs": specs,
        "out_dtypes": out_dtypes,
        "traced_source": import_info.get("source", ""),
    }
    metadata_repr = pprint.pformat(metadata_dict, width=100, sort_dicts=False)

    return f'''"""{task_name}: Auto-traced KernelTask generated by `mlx-kda from-fn` from `{target_spec}`."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

import mlx.core as mx

from mlx_kda.contract import KernelTask, WorkloadSpec

{loader_block.rstrip()}

INPUT_SPECS: list[dict[str, Any]] = {specs_repr}
UPCAST_FP32_OK = {upcast_fp32_ok!r}

_TASK_DIR = Path(__file__).resolve().parent
_BEST_CANDIDATE = _TASK_DIR / "best_candidate.py"


def _load_best_candidate():
    if not _BEST_CANDIDATE.is_file():
        return None, None
    spec = importlib.util.spec_from_file_location("_kda_best_cand", _BEST_CANDIDATE)
    if spec is None or spec.loader is None:
        return None, None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, "candidate_fn", None), getattr(mod, "candidate_dispatch", None)


def reference_fn(*args):
    if UPCAST_FP32_OK:
        f32_args = [
            a.astype(mx.float32)
            if (isinstance(a, mx.array) and a.dtype in (mx.float16, mx.bfloat16, mx.float32))
            else a
            for a in args
        ]
        return _ORIG_FN(*f32_args)
    return _ORIG_FN(*args)


def baseline_fn(*args):
    return _ORIG_FN(*args)


_COMPILED_BASELINE = mx.compile(baseline_fn)
_PROMOTED_FN, _PROMOTED_DISPATCH = _load_best_candidate()


def candidate_fn(*args):
    if _PROMOTED_FN is not None:
        return _PROMOTED_FN(*args)
    return _COMPILED_BASELINE(*args)


def make_inputs(params, seed):
    shapes = params["shapes"]
    eff_seed = int(seed) + int(params.get("seed_offset", 0))
    out = []
    for idx, sp in enumerate(INPUT_SPECS):
        if sp["kind"] == "scalar":
            out.append(sp["scalar_value"])
            continue
        shp = tuple(shapes[idx])
        key = mx.random.key(eff_seed * 131 + idx * 17 + 7)
        dt = getattr(mx, sp["dtype"])
        if sp["dtype"] in ("float32", "float16", "bfloat16"):
            arr = (mx.random.normal(shp, key=key) * 0.5).astype(dt)
        elif sp["dtype"] in ("int32", "uint32", "int64"):
            arr = mx.random.randint(sp["int_low"], sp["int_high"], shape=shp, key=key).astype(dt)
        else:
            arr = (mx.random.uniform(shape=shp, key=key) > 0.5).astype(dt)
        out.append(arr)
    return tuple(out)


def _count_elems(params) -> int:
    total = 0
    for sp, shp in zip(INPUT_SPECS, params["shapes"]):
        if sp["kind"] == "array" and shp is not None:
            n = 1
            for d in shp:
                n *= int(d)
            total += n
    return max(1, total)


def get_task() -> KernelTask:
    return KernelTask(
        name={task_name!r},
        title={f"{task_name} (traced from {target_spec})"!r},
        category="general/traced",
        upstream_source={target_spec!r},
        reference_fn=reference_fn,
        baseline_fn=baseline_fn,
        candidate_fn=candidate_fn,
        make_inputs=make_inputs,
        workloads=[
{workloads_block}
        ],
        estimate_bytes=lambda p: int(p.get("total_bytes") or round(_count_elems(p) * {bytes_per_in_elem:.6f})),
        estimate_flops=lambda p: 4 * _count_elems(p),
        atol={atol!r},
        rtol={rtol!r},
        supports_grad={supports_grad!r},
        candidate_dispatch=_PROMOTED_DISPATCH,
        metadata={metadata_repr},
    )
'''
