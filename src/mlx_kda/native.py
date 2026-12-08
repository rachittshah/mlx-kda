"""Zero-Xcode Metal introspection via a small runtime-compiled Objective-C++ helper.

The helper (`_metal_ext.mm`) is compiled with the system `clang++` on first use
and cached under `cache_dir()`. Every public function returns a plain dict and
never raises when Metal, clang++ or MLX is missing.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable, Sequence

from mlx_kda.contract import DispatchConfig
from mlx_kda.lock import gpu_benchmark_lock

ABI_VERSION = 1

_SOURCE_PATH = Path(__file__).with_name("_metal_ext.mm")
_COMPILE_FLAGS: tuple[str, ...] = (
    "-std=c++17",
    "-O2",
    "-ObjC++",
    "-fobjc-arc",
    "-dynamiclib",
    "-framework",
    "Metal",
    "-framework",
    "Foundation",
    "-framework",
    "IOKit",
)

MSL_PRELUDE = "#include <metal_stdlib>\nusing namespace metal;\ntypedef bfloat bfloat16_t;\n"

# Minimal subset of MLX's Metal utils that generated kernels commonly call when
# ensure_row_contiguous=False (shape/strides arguments).
MLX_HELPERS = """
#ifndef METAL_FUNC
#define METAL_FUNC inline
#endif
template <typename IdxT = int64_t>
METAL_FUNC IdxT elem_to_loc(uint elem, constant const int* shape,
                            constant const int64_t* strides, int ndim) {
  IdxT loc = 0;
  for (int i = ndim - 1; i >= 0 && elem > 0; --i) {
    loc += static_cast<IdxT>(elem % shape[i]) * IdxT(strides[i]);
    elem /= shape[i];
  }
  return loc;
}
"""

_LOCK = threading.Lock()
_LOADED: dict[str, ctypes.CDLL] = {}
_LAST_BUILD_ERROR: str | None = None
_BUILD_COUNT = 0  # number of clang++ invocations in this process (tests use it)

_GPU_INFO_KEYS: tuple[str, ...] = (
    "available",
    "backend",
    "name",
    "architecture",
    "model",
    "gpu_core_count",
    "metal_plugin_name",
    "performance_statistics",
    "has_unified_memory",
    "max_threadgroup_memory_length",
    "max_threads_per_threadgroup",
    "recommended_max_working_set_size",
    "max_buffer_length",
    "registry_id",
    "counter_sets",
    "supports_gpu_timestamp_counter",
    "supports_counter_sampling",
    "supports_family",
)


# ---------------------------------------------------------------------------
# Build + load
# ---------------------------------------------------------------------------


def cache_dir() -> Path:
    """Return `$MLX_KDA_CACHE_DIR` if set (read now), else `~/.cache/mlx-kda/`."""
    env = os.environ.get("MLX_KDA_CACHE_DIR")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "mlx-kda"


def last_build_error() -> str | None:
    """Return the most recent compile/load error message, if any."""
    return _LAST_BUILD_ERROR


def build_count() -> int:
    """Return how many times this process invoked clang++ for the helper."""
    return _BUILD_COUNT


def _is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def _dylib_path() -> Path:
    digest = hashlib.sha256()
    digest.update(_SOURCE_PATH.read_bytes())
    digest.update("\0".join(("clang++",) + _COMPILE_FLAGS).encode())
    return cache_dir() / f"_metal_ext-{digest.hexdigest()[:16]}.dylib"


def _configure(lib: ctypes.CDLL) -> None:
    for fn in ("mlxkda_query_gpu_info", "mlxkda_introspect_pipeline", "mlxkda_measure_overhead"):
        getattr(lib, fn).restype = ctypes.c_void_p
    lib.mlxkda_query_gpu_info.argtypes = []
    lib.mlxkda_introspect_pipeline.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.mlxkda_measure_overhead.argtypes = [ctypes.c_int]
    lib.mlxkda_free.argtypes = [ctypes.c_void_p]
    lib.mlxkda_free.restype = None
    lib.mlxkda_abi_version.argtypes = []
    lib.mlxkda_abi_version.restype = ctypes.c_int


def _compile(out_path: Path, clang: str) -> None:
    global _BUILD_COUNT
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=out_path.stem + ".", suffix=".tmp.dylib", dir=out_path.parent)
    os.close(fd)
    try:
        cmd = [clang, *_COMPILE_FLAGS, str(_SOURCE_PATH), "-o", tmp_name]
        _BUILD_COUNT += 1
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if proc.returncode != 0:
            raise RuntimeError(f"clang++ failed ({proc.returncode}): {proc.stderr.strip()[-4000:]}")
        os.replace(tmp_name, out_path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def load_native(force_rebuild: bool = False) -> ctypes.CDLL | None:
    """Compile (if needed) and load the Metal helper. Returns None instead of raising."""
    global _LAST_BUILD_ERROR
    if not _is_apple_silicon():
        _LAST_BUILD_ERROR = f"native helper requires macOS on arm64 (got {platform.system()}/{platform.machine()})"
        return None
    clang = shutil.which("clang++")
    if clang is None:
        _LAST_BUILD_ERROR = "clang++ not found on PATH (install Xcode Command Line Tools)"
        return None
    with _LOCK:
        try:
            path = _dylib_path()
            key = str(path.resolve())
            if not force_rebuild and key in _LOADED:
                return _LOADED[key]
            if force_rebuild or not path.exists():
                _compile(path, clang)
            lib = ctypes.CDLL(str(path))
            _configure(lib)
            abi = lib.mlxkda_abi_version()
            if abi != ABI_VERSION:
                raise RuntimeError(f"ABI mismatch: helper reports {abi}, expected {ABI_VERSION}")
            # A force rebuild loads a fresh copy; dlopen of the same path may return
            # the old image, so the memo still points at a working library.
            _LOADED[key] = lib
            _LAST_BUILD_ERROR = None
            return lib
        except Exception as exc:  # compile failure, dlopen failure, ABI mismatch
            _LAST_BUILD_ERROR = f"{type(exc).__name__}: {exc}"
            return None


def metal_available() -> bool:
    """True on Apple Silicon macOS with clang++ present and the helper loadable."""
    return load_native() is not None


def _call_json(lib: ctypes.CDLL, fn_name: str, *args: Any) -> dict[str, Any]:
    ptr = getattr(lib, fn_name)(*args)
    if not ptr:
        return {"ok": False, "error": f"{fn_name} returned NULL"}
    try:
        raw = ctypes.string_at(ptr)
    finally:
        lib.mlxkda_free(ptr)
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {"ok": False, "error": f"bad JSON from {fn_name}: {exc}"}


# ---------------------------------------------------------------------------
# GPU info
# ---------------------------------------------------------------------------


def _empty_gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {k: None for k in _GPU_INFO_KEYS}
    info["available"] = False
    info["backend"] = "none"
    return info


def _fallback_gpu_info(reason: str | None) -> dict[str, Any]:
    info = _empty_gpu_info()
    info["error"] = reason
    info["iokit_error"] = None
    try:
        import mlx.core as mx
    except Exception:
        return info
    try:
        if platform.system() == "Darwin" and mx.metal.is_available():
            info["backend"] = "metal"
        elif hasattr(mx, "cuda") and mx.cuda.is_available():
            info["backend"] = "mlx-cuda"
        else:
            info["backend"] = "mlx-cpu"
        dev = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        info["name"] = dev.get("device_name")
        info["model"] = dev.get("device_name")
        info["architecture"] = dev.get("architecture")
        info["recommended_max_working_set_size"] = dev.get("max_recommended_working_set_size")
        info["max_buffer_length"] = dev.get("max_buffer_length")
    except Exception as exc:
        info["error"] = f"{reason}; mlx fallback failed: {exc}"
    return info


def query_gpu_info() -> dict[str, Any]:
    """Return Metal device + IOKit accelerator properties (see spec for keys)."""
    lib = load_native()
    if lib is None:
        return _fallback_gpu_info(last_build_error())
    try:
        raw = _call_json(lib, "mlxkda_query_gpu_info")
    except Exception as exc:
        return _fallback_gpu_info(f"native call failed: {exc}")
    if not raw.get("available"):
        fb = _fallback_gpu_info(raw.get("error"))
        for k in ("model", "gpu_core_count", "metal_plugin_name", "performance_statistics"):
            if raw.get(k) is not None:
                fb[k] = raw[k]
        return fb
    info = _empty_gpu_info()
    info["error"] = None
    info.update({k: v for k, v in raw.items() if k in _GPU_INFO_KEYS or k in ("error", "iokit_error")})
    info.setdefault("iokit_error", None)
    return info


# ---------------------------------------------------------------------------
# Pipeline introspection
# ---------------------------------------------------------------------------


def _introspect_failure(error: str) -> dict[str, Any]:
    return {
        "ok": False,
        "compile_ms": None,
        "compiler_messages": "",
        "error": error,
        "max_total_threads_per_threadgroup": None,
        "thread_execution_width": None,
        "static_threadgroup_memory_length": None,
    }


def introspect_pipeline(msl_full_source: str, fn_name: str) -> dict[str, Any]:
    """Compile MSL at runtime and report compute pipeline limits for `fn_name`."""
    lib = load_native()
    if lib is None:
        return _introspect_failure(f"Metal helper unavailable: {last_build_error()}")
    try:
        raw = _call_json(
            lib, "mlxkda_introspect_pipeline", msl_full_source.encode("utf-8"), fn_name.encode("utf-8")
        )
    except Exception as exc:
        return _introspect_failure(f"native call failed: {exc}")
    result = _introspect_failure(raw.get("error") or "")
    result.update({k: v for k, v in raw.items() if k != "available"})
    result["ok"] = bool(raw.get("ok"))
    if result["ok"]:
        result["error"] = None
    return result


# ---------------------------------------------------------------------------
# MSL wrapping for mx.fast.metal_kernel bodies
# ---------------------------------------------------------------------------

# (attribute name as used in the body, MSL type, MSL attribute)
_THREAD_ATTRS: tuple[tuple[str, str, str], ...] = (
    ("thread_position_in_grid", "uint3", "thread_position_in_grid"),
    ("threads_per_grid", "uint3", "threads_per_grid"),
    ("grid_size", "uint3", "threads_per_grid"),
    ("threadgroup_position_in_grid", "uint3", "threadgroup_position_in_grid"),
    ("threadgroups_per_grid", "uint3", "threadgroups_per_grid"),
    ("thread_position_in_threadgroup", "uint3", "thread_position_in_threadgroup"),
    ("threads_per_threadgroup", "uint3", "threads_per_threadgroup"),
    ("thread_index_in_threadgroup", "uint", "thread_index_in_threadgroup"),
    ("thread_index_in_simdgroup", "uint", "thread_index_in_simdgroup"),
    ("simdgroup_index_in_threadgroup", "uint", "simdgroup_index_in_threadgroup"),
    ("threads_per_simdgroup", "uint", "threads_per_simdgroup"),
    ("simdgroups_per_threadgroup", "uint", "simdgroups_per_threadgroup"),
)

_KERNEL_NAME_RE = re.compile(r"(?:\[\[\s*kernel\s*\]\]|\bkernel)\s+void\s+([A-Za-z_]\w*)\s*\(")
_DTYPE_ALIASES = {
    "float32": "float",
    "float16": "half",
    "bfloat16": "bfloat16_t",
    "bfloat": "bfloat16_t",
    "int32": "int",
    "uint32": "uint",
    "int64": "int64_t",
    "uint64": "uint64_t",
    "int16": "short",
    "uint16": "ushort",
    "int8": "char",
    "uint8": "uchar",
    "bool_": "bool",
}


def _msl_type(dtype: str | None) -> str:
    if not dtype:
        return "float"
    d = str(dtype).replace("mlx.core.", "")
    return _DTYPE_ALIASES.get(d, d)


def _normalize_args(args: Sequence[tuple[str, str] | str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for a in args:
        if isinstance(a, str):
            out.append((a, "float"))
        else:
            name, dtype = a[0], (a[1] if len(a) > 1 else None)
            out.append((name, _msl_type(dtype)))
    return out


def _uses(body: str, token: str) -> bool:
    return re.search(rf"\b{re.escape(token)}\b", body) is not None


def _ensure_prelude(src: str) -> str:
    if "metal_stdlib" in src:
        return src
    return MSL_PRELUDE + src


def wrap_mlx_body_to_msl(
    cfg: DispatchConfig,
    inputs: Sequence[tuple[str, str] | str] | None = None,
    outputs: Sequence[tuple[str, str] | str] | None = None,
    *,
    include_helpers: bool = True,
) -> tuple[str, str]:
    """Turn a DispatchConfig into `(full_msl, fn_name)` for `introspect_pipeline`.

    Body-only configs need `inputs`/`outputs` as `(name, dtype)` pairs (or bare names,
    which default to float). Full-source configs are returned as-is plus the prelude.
    Raises ValueError for a body-only config without inputs/outputs.
    """
    header = cfg.msl_header or ""
    if not cfg.is_body_only:
        src = cfg.msl_source
        if header:
            # Put the header after the stdlib include so it can use Metal types.
            m = re.search(r"using\s+namespace\s+metal\s*;[^\n]*\n", src)
            src = src[: m.end()] + header + "\n" + src[m.end() :] if m else header + "\n" + src
        src = _ensure_prelude(src)
        names = _KERNEL_NAME_RE.findall(src)
        if not names:
            raise ValueError("no `kernel void <name>(` found in full MSL source")
        fn_name = cfg.kernel_name if cfg.kernel_name in names else names[0]
        return src, fn_name

    if inputs is None or outputs is None:
        raise ValueError("body-only DispatchConfig requires explicit inputs and outputs")
    ins = _normalize_args(inputs)
    outs = _normalize_args(outputs)
    body = cfg.msl_source
    fn_name = re.sub(r"\W", "_", cfg.kernel_name) or "mlxkda_kernel"
    if fn_name[0].isdigit():
        fn_name = "k_" + fn_name

    params: list[str] = []
    idx = 0
    for name, dtype in ins:
        params.append(f"const device {dtype}* {name} [[buffer({idx})]]")
        idx += 1
        if _uses(body, f"{name}_shape"):
            params.append(f"const constant int* {name}_shape [[buffer({idx})]]")
            idx += 1
        if _uses(body, f"{name}_strides"):
            params.append(f"const constant int64_t* {name}_strides [[buffer({idx})]]")
            idx += 1
        if _uses(body, f"{name}_ndim"):
            params.append(f"const constant int& {name}_ndim [[buffer({idx})]]")
            idx += 1
    for name, dtype in outs:
        params.append(f"device {dtype}* {name} [[buffer({idx})]]")
        idx += 1
    for token, typ, attr in _THREAD_ATTRS:
        if _uses(body, token):
            params.append(f"{typ} {token} [[{attr}]]")

    parts = [MSL_PRELUDE]
    if include_helpers:
        parts.append(MLX_HELPERS)
    if header:
        parts.append(header)
    parts.append(f"[[kernel]] void {fn_name}(\n  " + ",\n  ".join(params) + ") {\n" + body + "\n}\n")
    return "\n".join(parts), fn_name


# ---------------------------------------------------------------------------
# Capture MLX-generated source
# ---------------------------------------------------------------------------

_HOST_NAME_RE = re.compile(r'\[\[\s*host_name\(\s*"([A-Za-z_]\w*)"\s*\)\s*\]\]')
_GENERATED_RE = re.compile(r"Generated source code for `([^`]*)`:\s*\n```[^\n]*\n(.*?)\n```", re.DOTALL)


def _flush_c_stdio() -> None:
    try:
        libc = ctypes.CDLL(None)
        libc.fflush(None)
    except Exception:
        pass


def capture_mlx_kernel_msl(callable_fn: Callable[[], Any], header: str = "") -> list[tuple[str, str]]:
    """Run `callable_fn` with fd-level stdout capture and parse MLX verbose kernel source.

    `callable_fn` should build and evaluate an `mx.fast.metal_kernel(...)(..., verbose=True)`
    call. MLX only prints source the first time a kernel is compiled in a process.
    Pass the kernel's `header=` text via `header`; it is prepended only when the
    printed block does not already contain it.
    """
    sys.stdout.flush()
    _flush_c_stdio()
    saved = os.dup(1)
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        try:
            os.dup2(tmp.fileno(), 1)
            callable_fn()
        finally:
            try:
                sys.stdout.flush()
            except Exception:
                pass
            _flush_c_stdio()
            os.dup2(saved, 1)
            os.close(saved)
        tmp.seek(0)
        text = tmp.read().decode("utf-8", errors="replace")

    results: list[tuple[str, str]] = []
    for _label, block in _GENERATED_RE.findall(text):
        # Templated kernels are exported under their explicit-instantiation host_name.
        host = _HOST_NAME_RE.findall(block)
        names = host or _KERNEL_NAME_RE.findall(block)
        if not names:
            continue
        # MLX >= 0.32 already prints the header inside the block; only add it if absent.
        extra = header + "\n" if header and header.strip() not in block else ""
        results.append((MSL_PRELUDE + MLX_HELPERS + extra + block + "\n", names[0]))
    return results


# ---------------------------------------------------------------------------
# Command overhead
# ---------------------------------------------------------------------------


def _stats(samples: Sequence[float] | None, keys: Sequence[str]) -> dict[str, float] | None:
    if not samples:
        return None
    s = sorted(float(x) for x in samples)
    p95 = s[min(len(s) - 1, max(0, int(round(0.95 * len(s))) - 1))]
    table = {"median": statistics.median(s), "p95": p95, "min": s[0], "mean": statistics.fmean(s)}
    return {k: table[k] for k in keys}


def measure_gpu_command_overhead_us(iters: int = 200) -> dict[str, Any]:
    """Time `iters` single-threadgroup no-op dispatches (each in its own command buffer).

    Acquires `gpu_benchmark_lock()` internally (re-entrant within a thread).
    """
    result: dict[str, Any] = {
        "ok": False,
        "iters": int(iters),
        "empty_dispatch_us": None,
        "gpu_timestamp_supported": False,
        "timestamp_period_ns": None,
        "counter_dispatch_us": None,
        "cpu_roundtrip_us": None,
        "counter_error": None,
        "error": None,
    }
    lib = load_native()
    if lib is None:
        result["error"] = f"Metal helper unavailable: {last_build_error()}"
        return result
    try:
        with gpu_benchmark_lock():
            raw = _call_json(lib, "mlxkda_measure_overhead", int(iters))
    except Exception as exc:
        result["error"] = f"native call failed: {exc}"
        return result
    result["ok"] = bool(raw.get("ok"))
    result["error"] = raw.get("error")
    result["gpu_timestamp_supported"] = bool(raw.get("gpu_timestamp_supported"))
    result["timestamp_period_ns"] = raw.get("timestamp_period_ns")
    result["counter_error"] = raw.get("counter_error")
    result["cpu_timestamp_units"] = raw.get("cpu_timestamp_units")
    result["empty_dispatch_us"] = _stats(raw.get("empty_dispatch_us_samples"), ("median", "p95", "min", "mean"))
    result["cpu_roundtrip_us"] = _stats(raw.get("cpu_roundtrip_us_samples"), ("median", "p95"))
    result["counter_dispatch_us"] = _stats(raw.get("counter_dispatch_us_samples"), ("median", "p95", "min"))
    return result
