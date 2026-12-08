"""Process-wide GPU mutex for deterministic Apple Silicon benchmarking.

Apple Silicon shares a single integrated Metal GPU and unified memory bus.
Concurrent benchmarks distort DRAM bandwidth and latency numbers, so all
mlx-kda benchmark and profiler runs serialize through a file lock.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import tempfile
from pathlib import Path
from typing import Iterator

DEFAULT_LOCK_PATH = Path(
    os.environ.get("MLX_KDA_GPU_LOCK", Path(tempfile.gettempdir()) / "mlx-kda-gpu.lock")
)


@contextlib.contextmanager
def gpu_benchmark_lock(lock_path: Path = DEFAULT_LOCK_PATH) -> Iterator[None]:
    """Acquire an exclusive cross-process lock around Metal GPU measurements."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
