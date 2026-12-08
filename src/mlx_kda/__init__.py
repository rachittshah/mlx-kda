"""mlx-kda: Kernel Design Agents for Apple Silicon and MLX."""

from mlx_kda.contract import DispatchConfig, KernelTask, WorkloadSpec
from mlx_kda.lock import gpu_benchmark_lock

__version__ = "0.1.0"

__all__ = [
    "DispatchConfig",
    "KernelTask",
    "WorkloadSpec",
    "__version__",
    "gpu_benchmark_lock",
]
