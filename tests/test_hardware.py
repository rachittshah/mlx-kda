"""Spec database and live hardware detection."""

from __future__ import annotations

import pytest
from conftest import requires_metal

from mlx_kda.hardware import (
    MIB,
    MIN_COLD_RING_BYTES,
    SPEC_TABLE,
    cold_ring_bytes,
    detect_hardware,
    lookup_spec,
    parse_model,
)


def test_m4_max_sku_split():
    s32 = lookup_spec("Apple M4 Max", 32, "applegpu_g16s")
    s40 = lookup_spec("Apple M4 Max", 40, "applegpu_g16s")
    assert (s32.dram_gbps, s32.fp32_tflops, s32.slc_mb) == (410.0, 14.7, 36.0)
    assert (s40.dram_gbps, s40.fp32_tflops, s40.slc_mb) == (546.0, 18.4, 48.0)
    assert s32.slc_bytes == 36 * MIB
    assert s32.name == "Apple M4 Max (32-core GPU)"
    assert s32.peak_tflops("bfloat16") == s32.bf16_tflops == 14.7


@pytest.mark.parametrize(
    "model,cores,gbps,tflops,slc",
    [
        ("Apple M1", 8, 68.25, 2.6, 8),
        ("Apple M1 Max", 32, 400.0, 10.6, 48),
        ("Apple M2 Max", 38, 400.0, 13.6, 48),
        ("Apple M2 Ultra", 76, 800.0, 27.2, 96),
        ("Apple M3 Max", 30, 300.0, 10.6, 36),
        ("Apple M3 Max", 40, 400.0, 14.1, 48),
        ("Apple M4 Pro", 20, 273.0, 9.2, 24),
        ("Apple M5", 10, 153.0, 4.1, 8),
    ],
)
def test_known_skus(model, cores, gbps, tflops, slc):
    s = lookup_spec(model, cores)
    assert s is not None
    assert s.dram_gbps == gbps
    assert s.fp32_tflops == pytest.approx(tflops, abs=0.15)
    assert s.slc_mb == slc


def test_every_table_entry_is_consistent():
    for (family, tier, cores), s in SPEC_TABLE.items():
        assert s.gpu_cores == cores and s.family == family and s.tier == tier
        assert s.fp32_tflops == pytest.approx(cores * 256 * s.clock_ghz / 1000, abs=0.051)
        assert s.fp16_tflops == s.fp32_tflops
        assert s.architecture_hint.startswith("applegpu_g1")
        assert s.bf16_native == (family != "M1")


def test_parse_and_fallbacks():
    assert parse_model("Apple M4 Max") == ("M4", "Max")
    assert parse_model("Apple M2") == ("M2", "Base")
    assert parse_model("NVIDIA H100") is None
    # Unknown model string: resolve from the Metal architecture name + core count.
    s = lookup_spec(None, 32, "applegpu_g16s")
    assert (s.family, s.tier, s.dram_gbps) == ("M4", "Max", 410.0)
    # Unseen bin: nearest SKU of the same tier, FP32 scaled, flagged as an estimate.
    s = lookup_spec("Apple M4 Max", 36)
    assert s.source == "estimate" and s.dram_gbps == 410.0 and s.fp32_tflops == pytest.approx(16.6, abs=0.1)
    assert lookup_spec("Intel Iris", 96) is None
    assert lookup_spec(None, None, None) is None


def test_cold_ring_size():
    assert cold_ring_bytes(None) == MIN_COLD_RING_BYTES == 160 * MIB
    assert cold_ring_bytes(36 * MIB) == 160 * MIB  # 3 x 36 MB < 160 MB
    assert cold_ring_bytes(96 * MIB) == 288 * MIB  # Ultra: 3 x SLC wins


@requires_metal
def test_live_detection_matches_this_machine():
    hw = detect_hardware()
    info = hw.gpu_info
    assert hw.backend == "metal"
    assert info["gpu_core_count"] > 0
    assert hw.spec is not None
    assert hw.spec.gpu_cores == info["gpu_core_count"]
    assert "power" in info
    if info.get("model") == "Apple M4 Max" and info["gpu_core_count"] == 32:
        assert hw.peak_gbps == 410.0
        assert hw.peak_tflops("float32") == 14.7
        assert hw.slc_bytes == 36 * MIB
        assert hw.cold_ring_bytes == 160 * MIB
    d = hw.to_dict()
    assert d["spec"]["dram_gbps"] == hw.peak_gbps
