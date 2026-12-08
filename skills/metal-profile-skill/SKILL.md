---
name: metal-profile-skill
description: Use when profiling or diagnosing MLX Metal kernels on Apple Silicon (M1 to M5) without the Xcode app. Covers a slow mx.fast.metal_kernel, grid versus GPU core occupancy, SLC-warm versus DRAM-cold timing and memory bandwidth rooflines, register pressure and maxTotalThreadsPerThreadgroup, reading a .gputrace bundle, and any Apple Silicon kernel optimization where a change has to be measured before and after with the mlx-kda CLI.
---

# Metal profile skill

This skill teaches you to measure an MLX Metal kernel on an M-series GPU, explain why it is slow, and prove that a fix worked. It plays the role that Nsight Compute reports play on CUDA. Apple ships no equivalent command line profiler, so the `mlx-kda` CLI rebuilds the useful parts from Metal, IOKit and careful timing.

You need the repo synced (`uv sync`) and the Xcode Command Line Tools, because the native helper compiles with the system `clang++` on first use. You do not need the 30 GB Xcode app.

Work through the six phases in order. Each phase names the command to run and the fields to read. Load a reference chapter only when a phase sends you there.

## The six-phase workflow

### Phase 1: fingerprint the hardware

```bash
uv run mlx-kda hardware --json
```

Record `spec.name`, `gpu_cores`, `spec.dram_gbps`, `spec.fp32_tflops`, `slc_bytes` and `cold_ring_bytes`. A 32-core M4 Max peaks at 410 GB/s and a 40-core M4 Max at 546 GB/s, so the same latency gives two different roofline percentages. Check `gpu_info.power` too. If `low_power_mode` is true or `power_source` is the battery, fix that before you time anything.

Chapter 02 explains the fields and lists the per-chip numbers.

### Phase 2: correctness first

```bash
uv run mlx-kda verify examples/<task> --json
```

Five gates run against the float32 reference: `accuracy`, `strided`, `canary`, `special_values`, `determinism`. The command exits 1 when any gate fails. A candidate that fails a gate has no speed worth reporting, so stop and fix it before phase 3. Add `--fn baseline` once per task to confirm the baseline itself passes.

### Phase 3: warm and cold timing

```bash
uv run mlx-kda profile examples/<task> --json --out runs/<task>-cand_NN.json
```

The profiler times each implementation twice. `warm` reuses one set of inputs, so small inputs stay in the System Level Cache (SLC). `cold` cycles through a ring of distinct input clones larger than `max(160 MB, 3 x SLC)`, so each launch reads from DRAM. Read the cold number first. Promotion decisions use cold numbers only.

Both are pipelined per-dispatch medians: the harness queues several calls and evaluates them together. `warm_sync` and `cold_sync` are single round trips and include about 100 us of command buffer overhead on an M4 Max.

### Phase 4: pipeline introspection

When the task defines `candidate_dispatch`, the profiler compiles the kernel into a Metal pipeline and reports three limits under `pipeline` and `occupancy`:

| Field | Meaning | Healthy value |
| --- | --- | --- |
| `max_total_threads_per_threadgroup` | Largest threadgroup this compiled kernel accepts | 1024 |
| `thread_execution_width` | Simdgroup width | 32 on every M-series GPU |
| `static_threadgroup_memory_length` | Bytes of `threadgroup` arrays the kernel declares | At most 32768 |

A value under 1024 in the first row means the compiler reserved more registers per thread than a full threadgroup can hold. If `pipeline.ok` is false, read `pipeline.compiler_messages` before anything else.

Outside the profiler, call `mlx_kda.native.introspect_pipeline(msl_full_source, fn_name)` yourself. Chapter 02 has a runnable example.

### Phase 5: diagnose

Check the six dimensions in this order. Chapter 03 gives the formula, the threshold and a worked example for each.

1. Grid occupancy: threadgroups launched divided by GPU cores.
2. Cold roofline: achieved GB/s as a share of the DRAM peak, and the warm to cold gap.
3. Reduction cost: simdgroup functions against threadgroup barriers.
4. Load width: scalar loads against `vec<T, 4>` loads.
5. Register pressure and `simdgroup_matrix<T, 8, 8>` tiling.
6. Graph effects: `mx.compile` fusion and hidden copies from `ensure_row_contiguous=True`.

Then map the evidence to a tag. The CLI raises some tags for you. You assign the others from the source code and the gate report.

| Tag | Who raises it | Trigger |
| --- | --- | --- |
| `UNDER_OCCUPIED_GRID` | CLI | `occupancy.waves` under 1 |
| `SLC_CACHE_MIRAGE` | CLI | cold median at least 1.25x warm, or warm GB/s above the DRAM peak |
| `REGISTER_PRESSURE_CAPPED` | CLI | `max_total_threads_per_threadgroup` under 1024 |
| `MEMORY_BANDWIDTH_BOUND` | CLI | arithmetic intensity under the ridge point |
| `COMPUTE_BOUND` | CLI | arithmetic intensity over the ridge point |
| `CONTIGUOUS_COPY_OVERHEAD` | CLI | `strided_slowdown` over 1.5 |
| `DISPATCH_OVERHEAD_BOUND` | CLI | latency within 3x of `dispatch_floor_us` |
| `SCALAR_SERIAL_LOOP` | You | one thread walks a long loop while other lanes idle |
| `FAST_MATH_NAN` | You | gate 4 fails only with `math_mode` set to `relaxed` or `fast` |

Chapter 04 maps each tag to a hardware cause and a fix, with before and after kernels.

### Phase 6: fix, re-measure, promote or reject

Change one thing per candidate. Run phase 2 and phase 3 again. Then:

1. Append one line to `candidates.jsonl`, whether the candidate won or lost.
2. Append one row per workload to `benchmark.csv`.
3. Promote only if all five gates pass and the cold median beats the baseline on every non-holdout workload. Otherwise reject and write the reason.

Chapter 01 has the full loop, the file formats and the naming rule.

## Reading the JSON

The block below is cut down from a real `mlx-kda profile --json` run on an M4 Max (32-core GPU). Field names are the ones the CLI emits. Values are rounded to two decimals for this page. If your output differs, trust the output.

```json
{
  "task": "row_sumsq",
  "hardware": {
    "name": "Apple M4 Max (32-core GPU)", "architecture": "applegpu_g16s", "gpu_cores": 32,
    "peak_dram_gbps": 410.0, "peak_fp32_tflops": 14.7,
    "slc_bytes": 37748736, "cold_ring_bytes": 167772160,
    "power": {"power_source": "Battery Power", "low_power_mode": true}
  },
  "warnings": [
    "LOW_POWER_MODE: macOS Low Power Mode is on; GPU clocks and DRAM bandwidth are capped.",
    "ON_BATTERY: running on Battery Power; results may be throttled."
  ],
  "dispatch_floor_us": 8.11,
  "workloads": [{
    "name": "decode", "params": {"n": 1, "d": 262144}, "is_holdout": false,
    "estimated_bytes": 1048580, "estimated_flops": 524288, "ring_copies": 161,
    "impls": {
      "baseline": {
        "warm": {"median_us": 44.63, "p95_us": 267.5},
        "cold": {"median_us": 154.74, "p95_us": 306.25},
        "tags": ["SLC_CACHE_MIRAGE", "MEMORY_BANDWIDTH_BOUND"]
      },
      "candidate": {
        "warm": {"median_us": 1249.29, "p95_us": 2468.42, "mode": "pipelined", "inner": 4},
        "cold": {"median_us": 1356.45, "p95_us": 1391.0, "mode": "pipelined", "inner": 4},
        "cold_roofline": {
          "achieved_gbps": 0.77, "pct_dram_roofline": 0.19,
          "arithmetic_intensity": 0.5, "ridge_point": 35.85, "bound": "memory"
        },
        "pipeline": {
          "ok": true, "max_total_threads_per_threadgroup": 1024,
          "thread_execution_width": 32, "static_threadgroup_memory_length": 0
        },
        "occupancy": {
          "grid": [32, 1, 1], "threadgroup": [32, 1, 1], "total_threadgroups": 1,
          "gpu_cores": 32, "waves": 0.03125, "register_pressure_capped": false
        },
        "strided_slowdown": 1.27,
        "tags": ["UNDER_OCCUPIED_GRID", "MEMORY_BANDWIDTH_BOUND"]
      }
    },
    "speedups": {"candidate_vs_baseline_warm": 0.04, "candidate_vs_baseline_cold": 0.11}
  }]
}
```

Read it in this order:

1. `warnings`. This run was on battery with Low Power Mode on, so it cannot support a promotion. Plug in and rerun.
2. `speedups.candidate_vs_baseline_cold`. Here it is 0.11, so the candidate is about 9x slower than the baseline. Reject it.
3. `cold_roofline.pct_dram_roofline` and `bound`. The candidate reaches 0.19% of the 410 GB/s peak on a memory-bound workload, so nearly all of the bandwidth is unused.
4. `occupancy.waves`. One threadgroup on 32 cores gives 0.03125. That explains step 3 and raises `UNDER_OCCUPIED_GRID`.
5. `pipeline`. The limits are healthy (1024, 32, 0), so register pressure is ruled out.
6. `tags`, then `diagnosis`, which carries the evidence and a suggested fix for each tag.

The baseline row shows the other common trap. Its cold median is 3.5x its warm median, so the warm figure came from the SLC and the CLI tagged it `SLC_CACHE_MIRAGE`.

`mlx-kda verify --json` returns `passed`, a `summary` object with one `pass`, `fail` or `skipped` per gate, and a `gates` list with the failing cases under `details`.

## When you only have a .gputrace

A `.gputrace` is a folder that Metal writes when a process runs with `MTL_CAPTURE_ENABLED=1` and calls `mx.metal.start_capture(path)` and `mx.metal.stop_capture()`. Replaying one needs Xcode. You can still mine it without Xcode:

```python
from mlx_kda.gputrace import inspect_gputrace

info = inspect_gputrace("runs/decode.gputrace")
if info["ok"]:
    print(info["function_names"], len(info["msl_sources"]), info["total_bytes"])
else:
    print(info["error"])
```

The parser returns the capture `metadata`, the file list, any embedded Metal library with its `function_names`, and any kernel source it finds in `msl_sources`. It does not decode per-dispatch timing. A one-dispatch capture we made on an M4 Max produced three files (`index`, `metadata`, `store0`) with empty `function_names` and `msl_sources`, so expect some traces to yield only metadata.

Use what you recover as a pointer back to the kernel:

1. Find the kernel. MLX names generated functions `custom_kernel_<name>_...`, so a recovered function name leads to the `mx.fast.metal_kernel(name=...)` call in the source tree.
2. If you have the MSL source, run `introspect_pipeline` on it for the phase 4 limits.
3. Rebuild the call as a task with `mlx-kda init`, then run phases 2 to 6. A trace alone cannot support a speed claim.

## Reference chapters

| Chapter | Load it when |
| --- | --- |
| [reference/01-workflow.md](reference/01-workflow.md) | You are about to run the candidate loop, write `candidates.jsonl` or `benchmark.csv`, or decide a promotion |
| [reference/02-apple-agx-architecture.md](reference/02-apple-agx-architecture.md) | You need chip numbers, the meaning of a hardware field, or the reason a grid shape leaves cores idle |
| [reference/03-six-analysis-dimensions.md](reference/03-six-analysis-dimensions.md) | You have profile JSON and need formulas, thresholds and worked examples |
| [reference/04-diagnosis-playbook.md](reference/04-diagnosis-playbook.md) | You have a tag and need the cause, the fix and the confirming measurement |

## Rules that get work rejected

- Quote only numbers you measured in this session on this machine, with the chip and GPU core count next to them.
- Run one benchmark at a time. Wrap hand-written timing in `with mlx_kda.lock.gpu_benchmark_lock():`.
- Build cold rings from distinct buffers. `[x] * 64` is one buffer listed 64 times and stays in the SLC.
- Keep the reference, the tolerances and the workload list fixed. If a gate fails, change the kernel.
- Leave `math_mode` at `safe` unless gate 4 passes with the faster mode.
