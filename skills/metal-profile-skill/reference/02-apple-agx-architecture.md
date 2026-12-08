# 02 Apple AGX architecture for kernel authors

This chapter covers what you need to know about the M1 to M5 GPUs to read a profile. It is written for someone who knows CUDA. Apple publishes little about these GPUs, so each fact here is marked as published, estimated, or measured.

"Measured" means one session on an M4 Max (32-core GPU, `applegpu_g16s`), MLX 0.32.5, macOS 15.6. That machine was on battery with Low Power Mode on and shared its GPU with other jobs. Ratios held across repeated rounds. Absolute latencies would be lower on AC power. Re-measure on your chip before you rely on any of them.

## CUDA to Metal vocabulary

| CUDA | Metal on Apple GPUs | Size |
| --- | --- | --- |
| Warp | Simdgroup | 32 threads on every M-series generation |
| Block | Threadgroup | Up to 1024 threads |
| Shared memory | Threadgroup memory | 32 KB (`maxThreadgroupMemoryLength` is 32768) |
| Streaming multiprocessor | GPU core | 7 to 80 per chip |
| `__syncthreads()` | `threadgroup_barrier(mem_flags::mem_threadgroup)` | |
| Warp shuffle | `simd_sum`, `simd_max`, `simd_shuffle_down` and related functions | |
| L2 cache | System Level Cache (SLC), shared with the CPU | About 8 to 96 MB (estimates) |
| Grid of blocks | `grid` in `mx.fast.metal_kernel` | Counted in threads |

The last row trips up CUDA users. MLX passes `grid` to Metal as a thread count. The number of threadgroups is `ceil(grid / threadgroup)` on each axis. A call with `grid=(1024, 1, 1)` and `threadgroup=(1024, 1, 1)` launches one threadgroup.

## GPU generations

| Chip family | GPU generation | `architecture` prefix | Worth knowing |
| --- | --- | --- | --- |
| M1 | G13 | `applegpu_g13` | Static register and threadgroup memory allocation |
| M2 | G14 | `applegpu_g14` | Same model as G13 |
| M3 | G15 | `applegpu_g15` | First generation with Dynamic Caching |
| M4 | G16 | `applegpu_g16` | Dynamic Caching |
| M5 | G17 | `applegpu_g17` | Dynamic Caching, plus a neural accelerator in every GPU core |

This skill does not measure the M5 neural accelerators. The kernels here are plain compute shaders.

## Core anatomy

Each GPU core has 128 FP32 ALUs, arranged as 4 units that are each 32 lanes wide. A simdgroup of 32 threads executes one instruction across 32 lanes at once, the way a warp does.

The peak FP32 rate follows from that:

```text
FP32 FLOP/s = cores x 128 ALUs x 2 FLOP per FMA x clock
M4 Max, 32 cores: 32 x 128 x 2 x 1.797e9 = 14.7e12 (14.7 TFLOP/s)
M4 Max, 40 cores: 40 x 128 x 2 x 1.797e9 = 18.4e12 (18.4 TFLOP/s)
```

A threadgroup holds up to 1024 threads, which is 32 simdgroups. All threads of one threadgroup share its threadgroup memory and its barriers. The measurements at the end of this chapter fit a simple model: one threadgroup runs on one core, and the cores pick up threadgroups in waves.

Limits you can confirm from `mlx-kda hardware --json` under `gpu_info`:

- `max_threads_per_threadgroup`: `[1024, 1024, 1024]`
- `max_threadgroup_memory_length`: `32768`
- `gpu_core_count`: read from IOKit, `32` on the test machine

## Reading mx.device_info()

```python
import mlx.core as mx

info = mx.device_info()
arch = info["architecture"]  # "applegpu_g16s" on the test machine
generation = int("".join(ch for ch in arch.split("_g")[1] if ch.isdigit()))
family = {13: "M1", 14: "M2", 15: "M3", 16: "M4", 17: "M5"}.get(generation, "unknown")
print(info["device_name"], arch, family)
print(f"unified memory {info['memory_size'] / 2**30:.0f} GiB")
print(f"GPU working set {info['max_recommended_working_set_size'] / 2**30:.0f} GiB")
assert arch.startswith("applegpu_g")
```

The digits after `g` give the generation. The trailing letter is the die variant within that generation. The 32-core M4 Max we measured reports `applegpu_g16s`. Do not decode the tier (base, Pro, Max, Ultra) from that letter by hand.

`mx.device_info()` does not report the GPU core count, the memory bandwidth or the SLC size. `mlx-kda hardware --json` fills those in. It reads the model string and `gpu-core-count` from IOKit, then looks the SKU up in a table. You can read the raw IOKit value with `ioreg -r -c IOAccelerator -d 1 | grep gpu-core-count`.

## Per-chip numbers

DRAM bandwidth figures are Apple's published values. The FP32 column is computed with the formula above and the GPU clock values that `mlx-kda hardware` carries. Only the two M4 Max rows are cross-checked against published figures, so treat the other FP32 entries as estimates. Where two core counts share a row, the two FP32 values follow the same order.

| Chip | GPU cores | DRAM peak (GB/s) | FP32 peak (TFLOP/s, computed) | SLC (MB, estimate) |
| --- | --- | --- | --- | --- |
| M1 | 7 / 8 | 68.25 | 2.3 / 2.6 | 8 |
| M1 Pro | 14 / 16 | 200 | 4.6 / 5.3 | 24 |
| M1 Max | 24 / 32 | 400 | 8.0 / 10.6 | 48 |
| M1 Ultra | 48 / 64 | 800 | 15.9 / 21.2 | 96 |
| M2 | 8 / 10 | 100 | 2.9 / 3.6 | 8 |
| M2 Pro | 16 / 19 | 200 | 5.7 / 6.8 | 24 |
| M2 Max | 30 / 38 | 400 | 10.7 / 13.6 | 48 |
| M2 Ultra | 60 / 76 | 800 | 21.5 / 27.2 | 96 |
| M3 | 8 / 10 | 100 | 2.8 / 3.5 | 8 |
| M3 Pro | 14 / 18 | 150 | 4.9 / 6.4 | 18 |
| M3 Max, 30-core GPU | 30 | 300 | 10.6 | 36 |
| M3 Max, 40-core GPU | 40 | 400 | 14.1 | 48 |
| M3 Ultra | 60 / 80 | 819 | 21.2 / 28.3 | 96 |
| M4 | 8 / 10 | 120 | 3.3 / 4.1 | 8 |
| M4 Pro | 16 / 20 | 273 | 7.4 / 9.2 | 24 |
| M4 Max, 32-core GPU | 32 | 410 | 14.7 | 36 |
| M4 Max, 40-core GPU | 40 | 546 | 18.4 | 48 |
| M5 | 8 / 10 | 153 | 3.3 / 4.1 | 8 |
| M5 Pro (estimate) | 16 / 20 | 307 | 6.6 / 8.3 | 24 |
| M5 Max, 32-core GPU (estimate) | 32 | 460 | 13.4 | 36 |
| M5 Max, 40-core GPU (estimate) | 40 | 614 | 16.8 | 48 |

Three chips come in bandwidth variants that share a name. The M3 Max has 300 GB/s with the 30-core GPU and 400 GB/s with the 40-core GPU. The M4 Max has 410 GB/s with the 32-core GPU and 546 GB/s with the 40-core GPU. The M5 Max follows the same 32-core versus 40-core split in the spec table. Always record the GPU core count next to a roofline percentage. A kernel that moves 205 GB/s is at 50% on one M4 Max and 38% on the other.

Apple does not publish SLC sizes. The values above match `mlx-kda hardware` and scale with memory bus width: about 8 MB on base chips, 18 to 24 MB on Pro, 36 to 48 MB on Max and 96 MB on Ultra. Binned SKUs with narrower buses (M3 Pro, 30-core M3 Max, 32-core M4 Max) carry correspondingly smaller SLC estimates. The M5 Pro and M5 Max rows are estimates until measured on hardware; check `spec.source` and `slc_bytes` from `mlx-kda hardware --json` to see what the harness used.

The estimates do not need to be exact. A cold ring must exceed 3x the SLC, and the harness uses `max(160 MB, 3 x SLC)`. On the 32-core M4 Max that is `max(160, 108)`, so 160 MB. Even if the true SLC were 48 MB, the ring would still be more than 3x larger.

## Register file and maxTotalThreadsPerThreadgroup

Every thread needs registers for its live values. A core has a fixed register file, so the more registers each thread uses, the fewer threads fit at once. Metal exposes the result on a compiled `MTLComputePipelineState` as `maxTotalThreadsPerThreadgroup`. It starts at 1024 and drops when a kernel keeps many values live per thread. If your `threadgroup` asks for more threads than that limit, the dispatch is invalid.

The threshold is a property of the chip and the compiler version. Do not carry a number from one machine to another. Measure it. The sweep below raises register pressure on purpose by keeping `n_live` floats alive across a loop, then asks Metal for the limit.

```python
import mlx.core as mx
from mlx_kda import native
from mlx_kda.lock import gpu_benchmark_lock

def heavy_body(n_live):
    """Each thread keeps n_live accumulators alive across four passes."""
    return f"""
    uint i = thread_position_in_grid.x;
    float acc[{n_live}];
    for (uint k = 0; k < {n_live}; ++k) acc[k] = x[i * {n_live} + k];
    for (uint it = 1; it <= 4; ++it) {{
        for (uint k = 0; k < {n_live}; ++k) {{
            acc[k] = acc[k] * 0.5f + x[i * {n_live} + (k + it) % {n_live}];
        }}
    }}
    float s = 0;
    for (uint k = 0; k < {n_live}; ++k) s += acc[k] * float(k + 1);
    out[i] = s;
"""

def full_source(body):
    """The same signature MLX generates for this kernel (print it with verbose=True)."""
    return f"""
#include <metal_stdlib>
using namespace metal;
[[kernel]] void reg_probe(
  const device float* x [[buffer(0)]],
  device float* out [[buffer(1)]],
  uint3 thread_position_in_grid [[thread_position_in_grid]]) {{
{body}
}}
"""

for n_live in (4, 16, 64, 256, 1024):
    info = native.introspect_pipeline(full_source(heavy_body(n_live)), "reg_probe")
    assert info["ok"], info["compiler_messages"]
    print(n_live, info["max_total_threads_per_threadgroup"], info["thread_execution_width"])

# The body is a real mx.fast.metal_kernel body. Check it against pure MLX.
n_live, threads = 16, 256
kernel = mx.fast.metal_kernel(name="reg_probe", input_names=["x"], output_names=["out"], source=heavy_body(n_live))
x = mx.random.normal((threads, n_live)).astype(mx.float32)
with gpu_benchmark_lock():
    out = kernel(inputs=[x], grid=(threads, 1, 1), threadgroup=(32, 1, 1),
                 output_shapes=[(threads,)], output_dtypes=[mx.float32])[0]
    mx.eval(out)
acc = x
for it in range(1, 5):
    acc = acc * 0.5 + mx.roll(x, -it, axis=1)
ref = (acc * mx.arange(1, n_live + 1)).sum(axis=1)
assert mx.allclose(out, ref, rtol=1e-4, atol=1e-4)
```

How to use the sweep:

1. Start from your own kernel body and its generated signature. `verbose=True` on the first call prints the signature.
2. Scale the thing you suspect (accumulators per thread, a local array, an unrolled tile) and rerun.
3. The first size where `max_total_threads_per_threadgroup` falls under 1024 is the threshold for that chip.
4. Keep `threads_per_threadgroup` at or under the reported limit, or shrink the per-thread state.

Measured on the M4 Max (G16): the limit stayed at 1024 for every size in this sweep. It also stayed at 1024 for a 16384-float local array, for 256 named scalar accumulators and for 64 live `float4x4` values. We could not make it drop on this chip. `thread_execution_width` was 32 in every case.

We did not measure a G13 or G14 chip for this chapter. Those generations allocate registers statically, so expect the limit to fall there, and run the sweep to find where.

## Dynamic Caching on M3 and later

From the M3 on, the GPU allocates registers and threadgroup memory on demand at run time. Earlier generations reserve the worst case for every thread up front. Three consequences matter for profiling:

- The static pipeline limit stops being a useful signal on G15 and later. The M4 Max result above shows a kernel with heavy per-thread state still reporting 1024.
- Heavy per-thread state still costs time. It shows up as latency. Chapter 03, dimension 5, shows a matmul where fat threads were faster on one shape and 2x slower on another.
- Occupancy behaves differently from M1 and M2. A kernel tuned on an M2 can land on a different best threadgroup size on an M4. Re-run the sweep per generation.

On G15 and later, treat `REGISTER_PRESSURE_CAPPED` as a tag you will rarely see, and use cold latency as the test for per-thread state.

## Threadgroup memory

Threadgroup memory is limited to 32 KB per threadgroup. `static_threadgroup_memory_length` reports how many bytes of `threadgroup` arrays a compiled kernel declares.

Measured on the M4 Max: a kernel with `threadgroup float shared[8192];` reports 32768, and the same kernel with `shared[8193]` fails pipeline creation (`ok` is false). A `float` array of 1024 elements reports 4096.

A threadgroup array that the kernel writes and never reads can be removed by the compiler, in which case the field reports 0.

## Why decode-time kernels leave most cores idle

Kernels in `mlx-lm` often map one threadgroup to one batch item, one head or one row. At training shapes that gives hundreds of threadgroups. At decode time the batch is 1 and the sequence step is 1, so the same kernel launches a handful of threadgroups, sometimes one. One threadgroup occupies one core. On a 32-core M4 Max the other 31 cores do nothing, and the kernel sees 1/32 of the ALUs and a small share of the memory bandwidth.

You can see this directly. The probe below does a fixed amount of serial arithmetic per thread, so its latency depends only on how many threads run at once.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

SOURCE = """
    uint i = thread_position_in_grid.x;
    T v = x[i];
    T acc = 0;
    for (uint k = 0; k < iters; ++k) {
        acc = acc * T(0.999) + v;   // one FMA per step, each step waits for the last
    }
    out[i] = acc;
"""
kernel = mx.fast.metal_kernel(name="occupancy_probe", input_names=["x", "iters"],
                              output_names=["out"], source=SOURCE)

def probe(x, iters, threads_per_group):
    return kernel(inputs=[x, mx.array(iters, dtype=mx.uint32)], template=[("T", mx.float32)],
                  grid=(x.size, 1, 1), threadgroup=(threads_per_group, 1, 1),
                  output_shapes=[x.shape], output_dtypes=[x.dtype])[0]

x = mx.random.uniform(shape=(4096,)).astype(mx.float32)
iters = 2000
with gpu_benchmark_lock():
    few = probe(x, iters, 1024)  # 4 threadgroups of 1024 threads
    many = probe(x, iters, 32)   # 128 threadgroups of 32 threads
    mx.eval(few, many)
ref = x * (1 - 0.999**iters) / (1 - 0.999)  # geometric series
assert mx.allclose(few, ref, rtol=1e-3)
assert mx.allclose(many, ref, rtol=1e-3)
```

Measured on the 32-core M4 Max with `iters` set to 200000 (median of 5 interleaved rounds):

| Threadgroups of 32 threads | Waves (threadgroups / 32 cores) | Latency (us) | Relative to 1 threadgroup |
| --- | --- | --- | --- |
| 1 | 0.03 | 462 | 1.00 |
| 8 | 0.25 | 462 | 1.00 |
| 16 | 0.50 | 460 | 1.00 |
| 32 | 1.00 | 482 | 1.04 |
| 64 | 2.00 | 953 | 2.06 |
| 128 | 4.00 | 1434 | 3.10 |
| 256 | 8.00 | 2704 | 5.85 |

From 1 to 32 threadgroups the latency does not move. The GPU did 32x the work in the same time, which means the first run left 31 cores idle. Past 32 threadgroups the cores are all busy and latency climbs.

The climb is slower than the wave count predicts (5.85x at 8 waves), which suggests a core runs several simdgroups at once. So use waves as a threshold test: under 1.0 you are wasting cores, and above 1.0 the count stops telling you much.

The same effect with the thread count held at 4096:

| Threadgroup size | Threadgroups | Waves | Latency (us) |
| --- | --- | --- | --- |
| 1024 | 4 | 0.125 | 3984 |
| 256 | 16 | 0.50 | 1422 |
| 128 | 32 | 1.00 | 1456 |
| 64 | 64 | 2.00 | 1479 |
| 32 | 128 | 4.00 | 1495 |

The kernel, the 4096 threads and the arithmetic are identical in every row. Four big threadgroups took 2.8x as long as sixteen smaller ones. Shrinking the threadgroup from 1024 to 256 was the entire fix.

For a real kernel the fix is usually to split the work along another axis, so that a decode call still launches at least as many threadgroups as the chip has cores. Chapter 04 shows this for a row reduction under `UNDER_OCCUPIED_GRID`.
