"""mlx-kda: General-purpose Metal kernel design, verification, and profiling for MLX."""

from mlx_kda.contract import DispatchConfig, KernelTask, WorkloadSpec
from mlx_kda.lock import gpu_benchmark_lock
from mlx_kda.optimizer import optimize_task
from mlx_kda.tracer import record_call, trace_function_to_task

__version__ = "0.2.0"

__all__ = [
    "DispatchConfig",
    "KernelTask",
    "WorkloadSpec",
    "__version__",
    "gpu_benchmark_lock",
    "optimize_task",
    "record_call",
    "trace_function_to_task",
]
