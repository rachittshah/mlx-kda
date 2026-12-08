# 01 Workflow: profiling and candidate promotion

This chapter is the checklist for one kernel task, from the first baseline run to a promoted or rejected candidate. It assumes a task folder under `examples/<task>/` with a `task.py` that returns a `KernelTask` (see `src/mlx_kda/contract.py`).

The numbers in this chapter come from one session on an M4 Max (32-core GPU, `applegpu_g16s`) with MLX 0.32.5. That machine was on battery with Low Power Mode on, and the profiler said so in its `warnings`. Treat the numbers as examples of the format. Do not compare your latencies against them.

## Before you start

- Plug in. Turn Low Power Mode off. Close apps that draw to the screen a lot (video calls, browsers playing video, games).
- Run `uv sync`, then `uv run mlx-kda hardware --json`, and write the chip, GPU core count, DRAM peak and SLC estimate at the top of `docs/draft.md`.
- Confirm `gpu_info.power.low_power_mode` is false and `gpu_info.power.power_source` is AC.
- Look at `gpu_info.performance_statistics["Device Utilization %"]`. A value far above 0 while you are idle means another process is using the GPU.
- Verify the baseline once: `uv run mlx-kda verify examples/<task> --fn baseline`. If the baseline fails a gate, the reference or the tolerances are wrong. Fix the task before you write a candidate.
- Profile the baseline once and keep the file: `uv run mlx-kda profile examples/<task> --json --out runs/<task>-baseline.json`.

## The candidate loop

Repeat these steps for each idea in `docs/plan.md`. Finish one candidate before you start the next.

1. State the hypothesis in one sentence that names a hardware reason. Example: "at N=1 the kernel launches 1 threadgroup, so 31 of 32 cores idle."
2. Write the candidate in `kernels.py` under a new name. Change one thing relative to its parent.
3. Run the gates.

   ```bash
   uv run mlx-kda verify examples/<task> --json > runs/<task>-cand_NN-verify.json
   ```

   Exit code 1 means a gate failed. Log the candidate as rejected with the failing gate and go to step 7. Do not time it.
4. Profile it.

   ```bash
   uv run mlx-kda profile examples/<task> --json --out runs/<task>-cand_NN.json
   ```

5. Read the result in the order from `SKILL.md`: `warnings`, cold speedup, cold roofline, occupancy, pipeline, tags.
6. Decide with the promotion rule below.
7. Append one line to `candidates.jsonl` and one row per workload to `benchmark.csv`. Do this for rejected candidates too.
8. If the candidate lost, read its tags, open chapter 04 for the matching fix, and derive the next candidate from the best one so far.

`uv run mlx-kda leaderboard runs/` ranks every saved profile by cold median, which is a quick way to see the lineage.

## Naming candidates

Use `cand_NN_short_slug`.

- `NN` is a two-digit sequence number that only goes up. Never reuse a number, even for a candidate that failed a gate.
- The slug names the single change, in two or three words: `cand_01_lanes`, `cand_02_tiles`, `cand_03_vec4_loads`.
- `parent` is the candidate you edited to make this one, or `baseline` for the first.
- Keep every candidate callable in `kernels.py` until the task ships. `candidate_fn` in `task.py` points at the one under test.

A reader should be able to rebuild the story from the names alone: lanes, then tiles, then wider loads.

## What goes in each candidates.jsonl line

One JSON object per line. Every field is required.

| Field | Content |
| --- | --- |
| `id` | The candidate name, for example `cand_02_tiles` |
| `parent` | The `id` it was derived from, or `baseline` |
| `hypothesis` | Why this should be faster, tied to a hardware fact |
| `change` | What you changed in the code, in one sentence |
| `files` | Files touched, relative to the task folder |
| `verify` | `{"passed": bool, "gates_failed": [gate names]}` from `mlx-kda verify --json` |
| `warm_us` | Warm median per workload, in microseconds |
| `cold_us` | Cold median per workload, in microseconds |
| `speedup_cold_vs_baseline` | Baseline cold median divided by candidate cold median, per workload |
| `decision` | `promote` or `reject` |
| `reason` | The measurement or gate that decided it |

This line records a real rejected candidate from the session described above. It passed all five gates and was still 9x slower than the baseline on cold timing.

```json
{"id": "cand_01_lanes", "parent": "baseline", "hypothesis": "a serial per-row loop uses 1 of 32 lanes; striding the loop across one simdgroup and folding with simd_sum should cut latency", "change": "32 threads per row with simd_sum, one threadgroup per row", "files": ["kernels.py"], "verify": {"passed": true, "gates_failed": []}, "warm_us": {"decode": 1249.29}, "cold_us": {"decode": 1356.45}, "speedup_cold_vs_baseline": {"decode": 0.11}, "decision": "reject", "reason": "0.11x of baseline cold; UNDER_OCCUPIED_GRID with 1 threadgroup on 32 cores (waves 0.03)"}
```

For a candidate that failed a gate, leave `warm_us`, `cold_us` and `speedup_cold_vs_baseline` as empty objects and put the gate name in `gates_failed`.

## benchmark.csv columns

One row per candidate and workload. The header is fixed:

```text
candidate,workload,dtype,warm_median_us,warm_p95_us,cold_median_us,cold_p95_us,cold_gbps,dram_roofline_pct,threadgroups,gpu_cores,max_threads_per_tg,tags
```

Each column comes straight from the profile JSON, under `workloads[i].impls.<impl>` unless noted.

| Column | JSON field |
| --- | --- |
| `candidate` | The candidate `id`, or `baseline` |
| `workload` | `workloads[i].name` |
| `dtype` | The input dtype of the workload |
| `warm_median_us`, `warm_p95_us` | `warm.median_us`, `warm.p95_us` |
| `cold_median_us`, `cold_p95_us` | `cold.median_us`, `cold.p95_us` |
| `cold_gbps` | `cold_roofline.achieved_gbps` |
| `dram_roofline_pct` | `cold_roofline.pct_dram_roofline` |
| `threadgroups` | `occupancy.total_threadgroups` |
| `gpu_cores` | `hardware.gpu_cores` at the top level |
| `max_threads_per_tg` | `occupancy.max_total_threads_per_threadgroup` |
| `tags` | `tags`, joined with `;` so the cell needs no quoting |

The rejected candidate above gives this row:

```text
cand_01_lanes,decode,float32,1249.29,2468.42,1356.45,1391.00,0.77,0.19,1,32,1024,UNDER_OCCUPIED_GRID;MEMORY_BANDWIDTH_BOUND
```

Leave a cell empty when the profiler reports `null`, for example the occupancy columns of a baseline that has no `baseline_dispatch`.

## The five gates as promotion gates

`mlx-kda verify` runs all five by default. Gate 1 covers every workload, holdout shapes included, on three seeds. Gates 2 to 5 run on the non-holdout workloads.

| Gate | Name in JSON | What it runs | A failure usually means |
| --- | --- | --- | --- |
| 1 | `accuracy` | Every workload and seed against the float32 reference, within the task `atol` and `rtol` | A hardcoded size, a tail that is never processed, or a shape the kernel was tuned to |
| 2 | `strided` | The same inputs as sliced and transposed views | The kernel indexes as if memory were row-contiguous while `ensure_row_contiguous=False` |
| 3 | `canary` | Inputs carved from NaN-padded and sentinel-padded buffers, with the padding checked afterward | An out-of-bounds read or write, often in a vector load at the tail |
| 4 | `special_values` | Zeros, large magnitudes and `-inf` masks | A fast math mode, or overflow in exp-based code |
| 5 | `determinism` | Repeated launches compared bit for bit | A race on threadgroup memory, or atomics whose order changes the sum |

Gate 2 also times the strided run against the contiguous run and reports `strided_slowdown` under `details`. A slowdown is information for chapter 03. It does not fail the gate.

Never loosen `atol`, `rtol`, the reference or the workload list to get through a gate. If a candidate cannot handle some shape, reject it. A candidate that falls back to the baseline on hard shapes and reports the easy-shape speedup is a rejected candidate.

## The promotion rule

Promote a candidate only when all of these hold:

1. `verify` reports `passed: true` with all five gates run.
2. Its cold median beats the baseline cold median on every non-holdout workload. In the JSON, `speedups.candidate_vs_baseline_cold` is above 1.0 for each of them.
3. It does not slow any holdout workload by more than 5% on cold timing (the limit from `docs/agent-flow.md`).
4. The promoting profile ran on AC power with Low Power Mode off, which shows as an empty `warnings` list.

Warm wins do not count. A candidate that is 2x faster warm and equal cold has only improved a benchmark artifact. If the margin on some workload is under about 5%, rerun both baseline and candidate back to back and promote only if the sign holds.

If nothing meets the rule, say so in the task `README.md` and list what you tried. A logged negative result saves the next agent from repeating it.

## Avoiding GPU contention

Apple Silicon has one GPU and one memory bus, shared by every process. Two benchmarks that overlap both report wrong numbers.

- `mlx-kda profile` and `mlx-kda verify` take the benchmark lock themselves. Never start a second one in another terminal to save time. The second one only waits for the first.
- The lock is an exclusive `flock` on a file named `mlx-kda-gpu.lock` in the system temp folder (`tempfile.gettempdir()`). Set `MLX_KDA_GPU_LOCK` to move it. All agents on the machine must use the same path.
- Wrap any timing you write yourself in the same lock. Take it once around the whole measurement. (`mlx_kda.lock.gpu_benchmark_lock()` is re-entrant within one thread, though keeping a single outer `with` block avoids surprises across processes.)
- The lock only coordinates processes that ask for it. A browser tab or a model server ignores it, so close those.

When you need a quick comparison outside the profiler, use this pattern. It mirrors the harness: warm up for 50 ms, queue several calls, evaluate once, divide.

```python
import statistics
import time

import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

def median_us(fn, arg_sets, iters=10, inner=32, warmup_s=0.05):
    """Pipelined per-call latency. Pass one arg set for warm, a ring of clones for cold."""
    deadline = time.perf_counter() + warmup_s
    i = 0
    while time.perf_counter() < deadline:  # compile, then keep the GPU busy so clocks ramp up
        mx.eval(fn(*arg_sets[i % len(arg_sets)]))
        i += 1
    samples = []
    for i in range(iters):
        batch = [arg_sets[(i * inner + k) % len(arg_sets)] for k in range(inner)]
        t0 = time.perf_counter_ns()
        mx.eval([fn(*a) for a in batch])
        mx.synchronize()
        samples.append((time.perf_counter_ns() - t0) / 1e3 / inner)
    return statistics.median(samples)

x = mx.random.normal((1 << 20,)).astype(mx.float32)
mx.eval(x)
with gpu_benchmark_lock():
    a = median_us(lambda v: v * 2.0, [(x,)])
    b = median_us(lambda v: mx.exp(v), [(x,)])
print(f"scale {a:.1f} us, exp {b:.1f} us")
assert a > 0 and b > 0
```

Compare two variants in alternating rounds (A, B, A, B) and keep the median of the rounds. A single run of each can differ by 2x for reasons that have nothing to do with your change.

## Thermal and power notes

- Stay on AC power. On battery the GPU can run at lower clocks, and results get noisier.
- Turn Low Power Mode off. Check with `pmset -g | grep -i powermode` (older macOS prints `lowpowermode`). A value of 1 means it is on. The profiler copies this into `hardware.power` and adds `LOW_POWER_MODE` and `ON_BATTERY` to `warnings`.
- Keep bursts short, about 1.5 s of GPU work at a time. The harness aims for about 2 ms of GPU work per sample, so the default `--iters 50` stays well inside that. A fanless MacBook Air can throttle under sustained load.
- Let the machine idle for a few seconds between long runs, and never benchmark while a build or a model download is running.
- The harness keeps the GPU busy for at least 50 ms before it times anything, so the clocks have ramped up. Do the same in hand-written timing, or the first samples will be slow.

In the session behind this chapter, with Low Power Mode on and other agents using the GPU, medians for the same kernel moved by up to 2x between rounds. That is the noise level these rules remove.

## Final checklist

- [ ] Hardware fingerprint recorded, with chip and GPU core count.
- [ ] Baseline verified and profiled, JSON saved under `runs/`.
- [ ] Every candidate has a `candidates.jsonl` line and `benchmark.csv` rows, rejected ones included.
- [ ] The promoted candidate passes five gates and wins cold on every non-holdout workload.
- [ ] No holdout workload is more than 5% slower.
- [ ] The promoting profile has no warnings, and no other benchmark ran at the same time.
- [ ] `README.md` states the chip, the cold numbers and the commands to reproduce them.
