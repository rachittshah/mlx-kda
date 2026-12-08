# Agent flow

This page describes how one kernel moves through `mlx-kda`, from a slow function in `mlx-lm` to a measured, verified replacement that can go upstream or to the Hugging Face Hub. The flow follows the task-contract idea from NVlabs/kda and adapts it to Apple Silicon, where the GPU shares one memory bus with the CPU, the System Level Cache (SLC) can hide DRAM costs, and there is no Nsight Compute.

```mermaid
flowchart LR
    W["Wishlist issue or your own slow op"] --> T["Task dir: task.py, baseline.py"]
    T --> D["docs/draft.md"]
    D --> P["docs/plan.md"]
    P --> C["Candidate in kernels.py"]
    C --> V{"5 verifier gates"}
    V -- fail --> R["Reject, log reason"]
    V -- pass --> B["Warm and SLC-cold timing"]
    B --> L["candidates.jsonl + benchmark.csv"]
    R --> L
    L --> Q{"Beats baseline cold on every workload?"}
    Q -- no --> C
    Q -- yes --> S["README, upstream patch, HF export"]
```

## The task directory

Every kernel lives in its own folder under `examples/`. `mlx-kda init <name> --dir examples` creates the skeleton. A finished folder looks like this:

| File | What it holds |
| --- | --- |
| `task.py` | `get_task()` returning a `KernelTask` (see `src/mlx_kda/contract.py`) |
| `baseline.py` | The upstream implementation copied verbatim, plus a pure float32 reference |
| `kernels.py` | The candidate kernels and a non-Metal fallback |
| `docs/draft.md` | Diagnosis and ranked hypotheses, written before any kernel code |
| `docs/plan.md` | Ordered candidate list with a confirm and a drop condition for each |
| `candidates.jsonl` | One line per candidate, including the rejected ones |
| `benchmark.csv` | One row per candidate and workload |
| `upstream_mlx_lm.patch` | Unified diff against the upstream file |
| `test_*.py` | pytest checks against the float32 reference |
| `README.md` | Diagnosis, result table, how to reproduce |

`KernelTask` is the contract between the agent and the tools. It names the reference, baseline and candidate functions, an input factory `make_inputs(params, seed)`, the workloads (with `is_holdout=True` on shapes the agent should not tune for), byte and FLOP estimates for the roofline, tolerances, and optional `DispatchConfig` objects that describe the Metal grid and threadgroup so the profiler can compute occupancy and compile the pipeline for introspection.

## Draft, then plan

`docs/draft.md` answers four questions before anyone writes Metal:

1. What does the kernel compute, in one paragraph and one formula?
2. How many bytes must it move at minimum, and how many does the baseline move? On Apple Silicon most `mlx-lm` kernels at decode shapes are bandwidth bound or launch bound, so this ratio usually predicts the ceiling.
3. What did `mlx-kda profile` report? Copy the diagnosis tags (`UNDER_OCCUPIED_GRID`, `SLC_CACHE_MIRAGE`, `REGISTER_PRESSURE_CAPPED`, `MEMORY_BANDWIDTH_BOUND`, `COMPUTE_BOUND`, `CONTIGUOUS_COPY_OVERHEAD`, `DISPATCH_OVERHEAD_BOUND`) and the numbers behind them.
4. Which three to five changes could help, ranked by expected cold speedup, each tied to a hardware reason?

`docs/plan.md` turns the ranking into small steps. Each step changes one thing, so a regression points at one cause. Each step also says what result would make you drop it. Agents that skip this step tend to rewrite the whole kernel at once and then cannot tell which change broke a gate.

## Candidate lineage

`candidates.jsonl` keeps the history. Rejected candidates stay in the file because they stop the next agent from trying the same idea. A line looks like this:

```json
{"id": "cand_03_vec4_loads", "parent": "cand_02_reg_cache", "hypothesis": "raw is read with scalar loads; float4 loads cut load instructions by 4x", "change": "vec<T,4> loads on the D axis with a scalar tail", "files": ["kernels.py"], "verify": {"passed": true, "gates_failed": []}, "warm_us": {"decode": 18.4}, "cold_us": {"decode": 27.9}, "speedup_cold_vs_baseline": {"decode": 1.62}, "decision": "promote", "reason": "passes 5 gates, faster cold on all workloads"}
```

`benchmark.csv` has one row per candidate and workload:

```text
candidate,workload,dtype,warm_median_us,warm_p95_us,cold_median_us,cold_p95_us,cold_gbps,dram_roofline_pct,threadgroups,gpu_cores,max_threads_per_tg,tags
```

Write numbers only from runs you made in the same session on the same machine. Record the chip and GPU core count in the README, since a 32-core M4 Max (410 GB/s) and a 40-core M4 Max (546 GB/s) give different roofline percentages for the same latency.

## The five promotion gates

`mlx-kda verify <task_dir>` runs these against the candidate. A candidate that fails any gate is rejected, whatever its speed.

| Gate | What it checks | What it catches |
| --- | --- | --- |
| 1 Accuracy | Several seeds and the holdout shapes against the float32 reference | Hardcoded sizes, tuning to one seed |
| 2 Strided inputs | Sliced and transposed views as inputs | Kernels that assume row-contiguous memory, and hidden copies from `ensure_row_contiguous=True` |
| 3 Canary guards | Inputs carved out of NaN-padded buffers, guard regions checked after the run | Out-of-bounds reads and writes at tail sizes |
| 4 Special values | Zeros, large magnitudes, `-inf` masks where the task allows them | `math_mode="fast"` NaNs, overflow in softmax-like code |
| 5 Determinism | Bitwise equality across repeated launches | Races, atomics whose order changes the result |

## Timing rules

`mlx-kda profile` measures each function twice:

- SLC-warm: the same inputs every iteration. On a 36 MB SLC, inputs under a few MB stay in cache, and the result can exceed the DRAM peak. Treat warm numbers as a launch-overhead and compute floor.
- DRAM-cold: the harness clones the inputs into a ring larger than `max(160 MB, 3 x SLC)` and cycles through it, so each launch reads from DRAM. Promotion decisions use cold numbers.

Only one benchmark may use the GPU at a time. Every measurement in `mlx-kda` runs inside `mlx_kda.lock.gpu_benchmark_lock()`, a file lock in the system temp folder. If you write your own timing script, wrap it the same way. Keep bursts short (about 1.5 s), stay on AC power, and turn Low Power Mode off; the M-series GPU clocks down under sustained load on battery.

## Promotion rule

A candidate wins when it:

1. passes all five gates,
2. beats the baseline on cold median latency for every non-holdout workload, and
3. does not slow any holdout workload by more than 5%.

If no candidate meets the rule, the README says so and lists what was tried. A documented negative result is useful to the next person.

## Shipping

There are two exits.

The upstream route produces `upstream_mlx_lm.patch`, a unified diff against the file in `ml-explore/mlx-lm` that the kernel came from. Keep the patch minimal: same function name and signature, same fallback behavior when Metal is unavailable, and the test you used to check it.

The Hub route packages the kernel for the Hugging Face `kernels` library with `mlx-kda export-hf <task_dir> <out_dir>`. See [huggingface-export.md](huggingface-export.md).

## Where the skills fit

The agent loads two skills during this flow. `metal-profile-skill` covers measurement: reading `mlx-kda hardware` and `mlx-kda profile` output, the six analysis dimensions, and the diagnosis tags. `mlx-kernel-wiki` covers writing: working `mx.fast.metal_kernel` patterns for reductions, simdgroup matrices, vectorized loads and quantized weights, plus the benchmark traps that make a fake speedup look real. Install both with `scripts/install_skills.sh` and start a session with [prompts/basic-flow.md](../prompts/basic-flow.md).
