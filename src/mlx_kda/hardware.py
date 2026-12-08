"""SKU-aware Apple Silicon GPU spec database and live hardware detection.

Peak numbers come from Apple's published memory bandwidth figures and from the
GPU clock: every Apple GPU core has 128 FP32 ALUs, so

    FP32 TFLOP/s = cores * 128 lanes * 2 (FMA) * clock_GHz / 1000

FP16 and BF16 FMA run at the FP32 rate on Apple GPUs (no double-rate half).
M1 has no native bfloat, so BF16 there is emulated. SLC (system level cache)
size scales with the number of memory channels, so binned SKUs with fewer
channels (the 32-core M4 Max, the 30-core M3 Max) also get less SLC.

`source` on each spec records how firm the numbers are:
"apple" (bandwidth from Apple, TFLOP/s from a known clock), "derived"
(SLC or clock inferred from bus width), "estimate" (not yet measured).
"""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any

MIB = 1 << 20

# Minimum DRAM-cold ring size, whatever the SLC is.
MIN_COLD_RING_BYTES = 160 * MIB
COLD_RING_SLC_MULTIPLE = 3


@dataclass(frozen=True)
class ChipSpec:
    """Peak capabilities of one Apple Silicon GPU SKU."""

    family: str  # "M1" .. "M5"
    tier: str  # "Base" | "Pro" | "Max" | "Ultra"
    gpu_cores: int
    dram_gbps: float
    fp32_tflops: float
    fp16_tflops: float
    bf16_tflops: float
    slc_mb: float
    architecture_hint: str  # MTLDevice.architecture.name prefix, e.g. "applegpu_g16"
    clock_ghz: float
    bf16_native: bool = True
    source: str = "apple"

    @property
    def name(self) -> str:
        tier = "" if self.tier == "Base" else f" {self.tier}"
        return f"Apple {self.family}{tier} ({self.gpu_cores}-core GPU)"

    @property
    def slc_bytes(self) -> int:
        return int(self.slc_mb * MIB)

    def peak_tflops(self, dtype: str = "float32") -> float:
        d = dtype.lower().replace("mlx.core.", "")
        if d in ("float16", "half", "fp16"):
            return self.fp16_tflops
        if d in ("bfloat16", "bf16"):
            return self.bf16_tflops
        return self.fp32_tflops

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["name"] = self.name
        out["slc_bytes"] = self.slc_bytes
        return out


# GPU clock (GHz) per (family, tier). The M4 Max clock reproduces Apple's
# 18.4 TFLOP/s (40-core) and the commonly cited 14.7 TFLOP/s (32-core).
_CLOCK_GHZ: dict[tuple[str, str], float] = {
    ("M1", "Base"): 1.278, ("M1", "Pro"): 1.296, ("M1", "Max"): 1.296, ("M1", "Ultra"): 1.296,
    ("M2", "Base"): 1.398, ("M2", "Pro"): 1.398, ("M2", "Max"): 1.398, ("M2", "Ultra"): 1.398,
    ("M3", "Base"): 1.380, ("M3", "Pro"): 1.380, ("M3", "Max"): 1.380, ("M3", "Ultra"): 1.380,
    ("M4", "Base"): 1.600, ("M4", "Pro"): 1.800, ("M4", "Max"): 1.797,
    ("M5", "Base"): 1.620, ("M5", "Pro"): 1.620, ("M5", "Max"): 1.640,
}

_ARCH_GEN = {"M1": "g13", "M2": "g14", "M3": "g15", "M4": "g16", "M5": "g17"}

# (family, tier, gpu_cores, dram GB/s, SLC MB, source)
_SKUS: list[tuple[str, str, int, float, float, str]] = [
    ("M1", "Base", 7, 68.25, 8, "apple"),
    ("M1", "Base", 8, 68.25, 8, "apple"),
    ("M1", "Pro", 14, 200.0, 24, "apple"),
    ("M1", "Pro", 16, 200.0, 24, "apple"),
    ("M1", "Max", 24, 400.0, 48, "apple"),
    ("M1", "Max", 32, 400.0, 48, "apple"),
    ("M1", "Ultra", 48, 800.0, 96, "apple"),
    ("M1", "Ultra", 64, 800.0, 96, "apple"),
    ("M2", "Base", 8, 100.0, 8, "apple"),
    ("M2", "Base", 10, 100.0, 8, "apple"),
    ("M2", "Pro", 16, 200.0, 24, "apple"),
    ("M2", "Pro", 19, 200.0, 24, "apple"),
    ("M2", "Max", 30, 400.0, 48, "apple"),
    ("M2", "Max", 38, 400.0, 48, "apple"),
    ("M2", "Ultra", 60, 800.0, 96, "apple"),
    ("M2", "Ultra", 76, 800.0, 96, "apple"),
    ("M3", "Base", 8, 100.0, 8, "apple"),
    ("M3", "Base", 10, 100.0, 8, "apple"),
    ("M3", "Pro", 14, 150.0, 18, "derived"),
    ("M3", "Pro", 18, 150.0, 18, "derived"),
    ("M3", "Max", 30, 300.0, 36, "derived"),
    ("M3", "Max", 40, 400.0, 48, "apple"),
    ("M3", "Ultra", 60, 819.0, 96, "apple"),
    ("M3", "Ultra", 80, 819.0, 96, "apple"),
    ("M4", "Base", 8, 120.0, 8, "apple"),
    ("M4", "Base", 10, 120.0, 8, "apple"),
    ("M4", "Pro", 16, 273.0, 24, "derived"),
    ("M4", "Pro", 20, 273.0, 24, "derived"),
    ("M4", "Max", 32, 410.0, 36, "apple"),
    ("M4", "Max", 40, 546.0, 48, "apple"),
    ("M5", "Base", 8, 153.0, 8, "estimate"),
    ("M5", "Base", 10, 153.0, 8, "apple"),
    ("M5", "Pro", 16, 307.0, 24, "estimate"),
    ("M5", "Pro", 20, 307.0, 24, "estimate"),
    ("M5", "Max", 32, 460.0, 36, "estimate"),
    ("M5", "Max", 40, 614.0, 48, "estimate"),
]


def _make_spec(family: str, tier: str, cores: int, gbps: float, slc: float, source: str) -> ChipSpec:
    clock = _CLOCK_GHZ.get((family, tier), _CLOCK_GHZ.get((family, "Max"), 1.4))
    fp32 = round(cores * 128 * 2 * clock / 1000.0, 1)
    return ChipSpec(
        family=family,
        tier=tier,
        gpu_cores=cores,
        dram_gbps=gbps,
        fp32_tflops=fp32,
        fp16_tflops=fp32,
        bf16_tflops=fp32,
        slc_mb=float(slc),
        architecture_hint=f"applegpu_{_ARCH_GEN[family]}",
        clock_ghz=clock,
        bf16_native=family != "M1",
        source=source,
    )


SPEC_TABLE: dict[tuple[str, str, int], ChipSpec] = {
    (f, t, c): _make_spec(f, t, c, bw, slc, src) for (f, t, c, bw, slc, src) in _SKUS
}

_MODEL_RE = re.compile(r"\bM(\d)\b(?:\s+(Pro|Max|Ultra))?", re.I)
_ARCH_RE = re.compile(r"applegpu_g(\d+)([a-z]?)", re.I)


def parse_model(model: str | None) -> tuple[str, str] | None:
    """`"Apple M4 Max"` -> `("M4", "Max")`."""
    if not model:
        return None
    m = _MODEL_RE.search(model)
    if not m:
        return None
    tier = (m.group(2) or "Base").capitalize()
    return f"M{m.group(1)}", tier


def _family_from_arch(architecture: str | None) -> str | None:
    if not architecture:
        return None
    m = _ARCH_RE.search(architecture)
    if not m:
        return None
    gen = int(m.group(1))
    return {13: "M1", 14: "M2", 15: "M3", 16: "M4", 17: "M5"}.get(gen)


def _tier_from_cores(family: str, cores: int) -> str:
    # Pick the tier whose core-count range is closest.
    best, best_d = "Base", 10**9
    for (f, t, c) in SPEC_TABLE:
        if f == family and abs(c - cores) < best_d:
            best, best_d = t, abs(c - cores)
    return best


def lookup_spec(model: str | None, gpu_core_count: int | None, architecture: str | None = None) -> ChipSpec | None:
    """Resolve the exact SKU from the IOKit model string, core count and Metal architecture name.

    Exact (family, tier, cores) matches return the table entry. A core count that is not in the
    table (a future bin) reuses the nearest SKU of the same tier with FP32 scaled by core count,
    and `source="estimate"`.
    """
    parsed = parse_model(model)
    family, tier = parsed if parsed else (None, None)
    if family is None:
        family = _family_from_arch(architecture)
        if family is None:
            return None
        tier = _tier_from_cores(family, gpu_core_count) if gpu_core_count else "Base"
    if family not in _ARCH_GEN:
        return None
    candidates = [s for (f, t, _c), s in SPEC_TABLE.items() if f == family and t == tier]
    if not candidates:
        return None
    if not gpu_core_count:
        return max(candidates, key=lambda s: s.gpu_cores)
    exact = SPEC_TABLE.get((family, tier, int(gpu_core_count)))
    if exact is not None:
        return exact
    near = min(candidates, key=lambda s: abs(s.gpu_cores - gpu_core_count))
    return _make_spec(family, tier, int(gpu_core_count), near.dram_gbps, near.slc_mb, "estimate")


def cold_ring_bytes(slc_bytes: int | None) -> int:
    """Total bytes a DRAM-cold input ring must span so no dispatch reuses SLC-resident data."""
    return max(MIN_COLD_RING_BYTES, COLD_RING_SLC_MULTIPLE * int(slc_bytes or 0))


@dataclass
class HardwareProfile:
    """Live GPU info plus the matched peak spec."""

    backend: str  # "metal" | "mlx-cuda" | "mlx-cpu" | "none"
    gpu_info: dict[str, Any] = field(default_factory=dict)
    spec: ChipSpec | None = None

    @property
    def gpu_cores(self) -> int | None:
        return self.gpu_info.get("gpu_core_count") or (self.spec.gpu_cores if self.spec else None)

    @property
    def slc_bytes(self) -> int | None:
        return self.spec.slc_bytes if self.spec else None

    @property
    def cold_ring_bytes(self) -> int:
        return cold_ring_bytes(self.slc_bytes)

    @property
    def peak_gbps(self) -> float | None:
        return self.spec.dram_gbps if self.spec else None

    def peak_tflops(self, dtype: str = "float32") -> float | None:
        return self.spec.peak_tflops(dtype) if self.spec else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "gpu_info": self.gpu_info,
            "spec": self.spec.to_dict() if self.spec else None,
            "gpu_cores": self.gpu_cores,
            "slc_bytes": self.slc_bytes,
            "cold_ring_bytes": self.cold_ring_bytes,
        }


def _ioreg_fallback() -> dict[str, Any]:
    """Read model / gpu-core-count via the `ioreg` CLI when the native shim cannot build."""
    if platform.system() != "Darwin" or not shutil.which("ioreg"):
        return {}
    try:
        out = subprocess.run(
            ["ioreg", "-r", "-c", "IOAccelerator", "-d", "1"],
            capture_output=True, text=True, timeout=10, check=False,
        ).stdout
    except Exception:
        return {}
    info: dict[str, Any] = {}
    if m := re.search(r'"model" = "([^"]+)"', out):
        info["model"] = m.group(1)
    if m := re.search(r'"gpu-core-count" = (\d+)', out):
        info["gpu_core_count"] = int(m.group(1))
    if m := re.search(r'"MetalPluginName" = "([^"]+)"', out):
        info["metal_plugin_name"] = m.group(1)
    return info


def power_state() -> dict[str, Any]:
    """Power source and Low Power Mode (macOS `pmset`). Low Power Mode caps GPU clocks and DRAM bandwidth."""
    state: dict[str, Any] = {"power_source": None, "low_power_mode": None}
    if platform.system() != "Darwin" or not shutil.which("pmset"):
        return state
    try:
        batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5, check=False).stdout
        if m := re.search(r"drawing from '([^']+)'", batt):
            state["power_source"] = m.group(1)
        cfg = subprocess.run(["pmset", "-g"], capture_output=True, text=True, timeout=5, check=False).stdout
        if m := re.search(r"^\s*(?:lowpowermode|powermode)\s+(\d+)", cfg, re.M):
            state["low_power_mode"] = m.group(1) == "1"
    except Exception:
        pass
    return state


def _mlx_backend() -> tuple[str, dict[str, Any]]:
    try:
        import mlx.core as mx
    except Exception:
        return "none", {}
    info: dict[str, Any] = {}
    try:
        info = dict(mx.device_info())
    except Exception:
        pass
    try:
        if mx.metal.is_available():
            return "metal", info
    except Exception:
        pass
    try:
        if mx.cuda.is_available():
            return "mlx-cuda", info
    except Exception:
        pass
    return "mlx-cpu", info


def detect_hardware() -> HardwareProfile:
    """Query the live GPU (native Metal shim first, then ioreg / MLX) and attach the matched spec."""
    gpu_info: dict[str, Any] = {}
    try:
        from mlx_kda import native

        gpu_info = dict(native.query_gpu_info())
    except Exception as exc:  # pragma: no cover - shim import failure
        gpu_info = {"available": False, "error": str(exc)}

    backend, mlx_info = _mlx_backend()
    if not gpu_info.get("available"):
        gpu_info.update({k: v for k, v in _ioreg_fallback().items() if not gpu_info.get(k)})
        if mlx_info:
            gpu_info.setdefault("name", mlx_info.get("device_name"))
            gpu_info.setdefault("architecture", mlx_info.get("architecture"))
            gpu_info.setdefault("recommended_max_working_set_size", mlx_info.get("max_recommended_working_set_size"))
    else:
        backend = "metal"
    gpu_info.setdefault("backend", backend)
    gpu_info.setdefault("power", power_state())
    model = gpu_info.get("model") or gpu_info.get("name")
    spec = None
    if backend == "metal" or platform.system() == "Darwin":
        spec = lookup_spec(model, gpu_info.get("gpu_core_count"), gpu_info.get("architecture"))
    return HardwareProfile(backend=backend, gpu_info=gpu_info, spec=spec)
