"""Turn roofline, latency and occupancy numbers into structured diagnosis tags."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

UNDER_OCCUPIED_GRID = "UNDER_OCCUPIED_GRID"
SLC_CACHE_MIRAGE = "SLC_CACHE_MIRAGE"
REGISTER_PRESSURE_CAPPED = "REGISTER_PRESSURE_CAPPED"
MEMORY_BANDWIDTH_BOUND = "MEMORY_BANDWIDTH_BOUND"
COMPUTE_BOUND = "COMPUTE_BOUND"
CONTIGUOUS_COPY_OVERHEAD = "CONTIGUOUS_COPY_OVERHEAD"
DISPATCH_OVERHEAD_BOUND = "DISPATCH_OVERHEAD_BOUND"

ALL_TAGS = (
    UNDER_OCCUPIED_GRID,
    SLC_CACHE_MIRAGE,
    REGISTER_PRESSURE_CAPPED,
    MEMORY_BANDWIDTH_BOUND,
    COMPUTE_BOUND,
    CONTIGUOUS_COPY_OVERHEAD,
    DISPATCH_OVERHEAD_BOUND,
)

# Thresholds (documented so agents can reason about them).
MIRAGE_COLD_OVER_WARM = 1.25  # cold latency this much slower than warm => warm number came from SLC
MIRAGE_WARM_OVER_PEAK = 1.0  # warm GB/s above DRAM peak is only possible from SLC
STRIDED_SLOWDOWN = 1.5  # strided input this much slower => hidden contiguous copy
DISPATCH_FLOOR_MULTIPLE = 3.0  # latency within 3x of the empty-dispatch floor => launch bound
UNDER_OCCUPIED_WAVES = 1.0


@dataclass
class Diagnosis:
    tag: str
    severity: str  # "info" | "warn" | "critical"
    evidence: dict[str, Any] = field(default_factory=dict)
    suggestion: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def diagnose(
    *,
    warm: dict[str, Any] | None = None,
    cold: dict[str, Any] | None = None,
    warm_roofline: dict[str, Any] | None = None,
    cold_roofline: dict[str, Any] | None = None,
    occupancy: dict[str, Any] | None = None,
    peak_gbps: float | None = None,
    strided_slowdown: float | None = None,
    dispatch_floor_us: float | None = None,
) -> list[Diagnosis]:
    """Emit diagnosis tags for one implementation on one workload."""
    tags: list[Diagnosis] = []

    if occupancy:
        waves = occupancy.get("waves")
        if waves is not None and waves < UNDER_OCCUPIED_WAVES:
            tags.append(Diagnosis(
                UNDER_OCCUPIED_GRID, "critical" if waves < 0.5 else "warn",
                {"waves": waves, "total_threadgroups": occupancy.get("total_threadgroups"),
                 "gpu_cores": occupancy.get("gpu_cores")},
                "Fewer threadgroups than GPU cores: split the work along another axis "
                "(heads, batch, or a sequence/feature tile) so every core gets at least one threadgroup.",
            ))
        mt = occupancy.get("max_total_threads_per_threadgroup")
        if occupancy.get("register_pressure_capped"):
            tags.append(Diagnosis(
                REGISTER_PRESSURE_CAPPED,
                "critical" if occupancy.get("threadgroup_exceeds_pipeline_limit") else "warn",
                {"max_total_threads_per_threadgroup": mt,
                 "threads_per_threadgroup": occupancy.get("threads_per_threadgroup")},
                "The compiler lowered maxTotalThreadsPerThreadgroup below 1024 because each thread uses "
                "too many registers. Shrink per-thread arrays, keep fewer values live across loops, or "
                "move tiles to threadgroup memory / simdgroup_matrix.",
            ))

    w_med = (warm or {}).get("median_us")
    c_med = (cold or {}).get("median_us")
    warm_gbps = (warm_roofline or {}).get("achieved_gbps")
    if w_med and c_med:
        ratio = c_med / w_med
        over_peak = bool(peak_gbps and warm_gbps and warm_gbps > MIRAGE_WARM_OVER_PEAK * peak_gbps)
        if ratio >= MIRAGE_COLD_OVER_WARM or over_peak:
            tags.append(Diagnosis(
                SLC_CACHE_MIRAGE, "warn",
                {"cold_over_warm": ratio, "warm_gbps": warm_gbps, "peak_dram_gbps": peak_gbps},
                "The warm number is served from the SLC. Report the DRAM-cold latency; in a real model "
                "the inputs are not cache resident.",
            ))

    roof = cold_roofline or warm_roofline
    if roof and roof.get("bound"):
        if roof["bound"] == "memory":
            tags.append(Diagnosis(
                MEMORY_BANDWIDTH_BOUND, "info",
                {"arithmetic_intensity": roof.get("arithmetic_intensity"), "ridge_point": roof.get("ridge_point"),
                 "pct_dram_roofline": roof.get("pct_dram_roofline")},
                "Below the ridge point: cut bytes (fuse passes, keep intermediates in registers, use "
                "vectorized float4/half4 loads) rather than FLOPs.",
            ))
        else:
            tags.append(Diagnosis(
                COMPUTE_BOUND, "info",
                {"arithmetic_intensity": roof.get("arithmetic_intensity"), "ridge_point": roof.get("ridge_point"),
                 "pct_alu_roofline": roof.get("pct_alu_roofline")},
                "Above the ridge point: use simdgroup_matrix tiles, reduce redundant math, and check that "
                "the FP32 ALUs are fed (no serial scalar loops).",
            ))

    if strided_slowdown is not None and strided_slowdown > STRIDED_SLOWDOWN:
        tags.append(Diagnosis(
            CONTIGUOUS_COPY_OVERHEAD, "warn",
            {"strided_slowdown": strided_slowdown},
            "Strided inputs are much slower, which usually means ensure_row_contiguous=True is copying "
            "them first. Index with the input strides (elem_to_loc) or make the producer emit contiguous data.",
        ))

    lat = c_med or w_med
    if lat and dispatch_floor_us and lat < DISPATCH_FLOOR_MULTIPLE * dispatch_floor_us:
        tags.append(Diagnosis(
            DISPATCH_OVERHEAD_BOUND, "info",
            {"latency_us": lat, "dispatch_floor_us": dispatch_floor_us},
            "Latency is close to the empty-dispatch floor: fuse with neighbouring ops or batch more work "
            "per launch; the kernel body is not the bottleneck.",
        ))
    return tags


def tag_names(diags: list[Diagnosis] | list[dict[str, Any]]) -> list[str]:
    return [d.tag if isinstance(d, Diagnosis) else d["tag"] for d in diags]
