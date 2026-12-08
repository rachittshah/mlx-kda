"""Shared pytest fixtures and markers for mlx-kda."""

from __future__ import annotations

import platform

import pytest

IS_APPLE_SILICON = platform.system() == "Darwin" and platform.machine() == "arm64"

try:  # MLX only installs on Apple Silicon (or with the cuda/cpu extras).
    import mlx.core as mx

    HAS_MLX = True
    HAS_METAL = bool(mx.metal.is_available())
except Exception:  # pragma: no cover - non-MLX hosts
    mx = None
    HAS_MLX = False
    HAS_METAL = False

requires_mlx = pytest.mark.skipif(not HAS_MLX, reason="MLX is not installed")
requires_metal = pytest.mark.skipif(not HAS_METAL, reason="Metal GPU is not available")


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path_factory, monkeypatch):
    """Keep compiled dylibs in one shared per-session cache so tests never touch the user cache."""
    cache = tmp_path_factory.getbasetemp() / "mlx-kda-cache"
    cache.mkdir(exist_ok=True)
    monkeypatch.setenv("MLX_KDA_CACHE_DIR", str(cache))
    yield
