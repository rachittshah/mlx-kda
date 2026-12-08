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
import threading
from pathlib import Path
from typing import Iterator

DEFAULT_LOCK_PATH = Path(
    os.environ.get("MLX_KDA_GPU_LOCK", Path(tempfile.gettempdir()) / "mlx-kda-gpu.lock")
)


# flock() locks belong to an open file description, so a second open() of the same
# file in the same process would block on itself. Track per-path depth so nested
# `with gpu_benchmark_lock():` blocks (harness -> verifier timing -> native probe)
# re-enter instead of deadlocking.
_STATE_GUARD = threading.Lock()
_HELD: dict[str, tuple[threading.RLock, list[int]]] = {}


def _thread_lock(key: str) -> tuple[threading.RLock, list[int]]:
    with _STATE_GUARD:
        if key not in _HELD:
            _HELD[key] = (threading.RLock(), [0])
        return _HELD[key]


@contextlib.contextmanager
def gpu_benchmark_lock(lock_path: Path = DEFAULT_LOCK_PATH) -> Iterator[None]:
    """Acquire an exclusive cross-process lock around Metal GPU measurements.

    Re-entrant within one thread; other threads in the process wait on an RLock,
    other processes wait on the file lock.
    """
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    rlock, depth = _thread_lock(str(lock_path.resolve()))
    with rlock:
        if depth[0] > 0:
            depth[0] += 1
            try:
                yield
            finally:
                depth[0] -= 1
            return
        with open(lock_path, "a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            depth[0] = 1
            try:
                yield
            finally:
                depth[0] = 0
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
