# Basic flow: one MLX kernel, one task directory, one agent session

Paste this prompt into Claude Code, Codex or Antigravity from the repo root after you fill in the bracketed fields. It drives one kernel from a stock `mlx-lm` implementation to a verified, measured candidate. It assumes the two skills are installed (`scripts/install_skills.sh`) and the package is synced (`uv sync`).

---

You are optimizing one Metal kernel for Apple Silicon with MLX. Work only inside `examples/[TASK_NAME]/`. Do not edit `src/mlx_kda/`.

Target
- Kernel: [KERNEL, e.g. `gated_delta_update`]
- Upstream source: [e.g. `ml-explore/mlx-lm: mlx_lm/models/gated_delta.py`, commit or version]
- Chip: [e.g. M4 Max, 32-core GPU, 410 GB/s]. Confirm with `uv run mlx-kda hardware --json` before you plan anything.
- Workloads: [list of named shapes with dtypes, plus at least one holdout shape that is not a power of two]
- Correctness bar: [atol / rtol against a float32 reference, special values that must survive]

Skills to load
- `metal-profile-skill` for measurement, the six analysis dimensions and the diagnosis tags.
- `mlx-kernel-wiki` for working `mx.fast.metal_kernel` patterns and the reward hacking traps.

Steps

1. Scaffold. Run `uv run mlx-kda init [TASK_NAME] --dir examples` if `examples/[TASK_NAME]/` does not exist. Copy the upstream kernel verbatim into `baseline.py` and write a pure float32 `reference` function next to it. Fill in `task.py` so `get_task()` returns a `KernelTask` with every workload, `estimate_bytes` and `estimate_flops`.

2. Baseline facts. Run `uv run mlx-kda verify examples/[TASK_NAME] --fn baseline` on the baseline itself, then `uv run mlx-kda profile examples/[TASK_NAME] --json --out runs/[TASK_NAME]-baseline.json`. Record the warm and cold latency, achieved cold GB/s against the DRAM peak, threadgroups launched versus GPU cores, and `max_total_threads_per_threadgroup` for the baseline pipeline.

3. Draft. Write `docs/draft.md`: what the kernel computes, the bytes it must move, the bytes the baseline moves, the diagnosis tags the profiler raised, and three to five hypotheses ranked by expected cold speedup. Each hypothesis names the hardware reason (for example "decode launches 1 threadgroup on 1 of 32 cores").

4. Plan. Turn the draft into `docs/plan.md`: an ordered list of small candidates, each with one change, the measurement that would confirm it, and the condition that would make you drop it. Stop and show me the plan before you write kernel code.

5. Candidate loop. For each candidate:
   - Write it in `kernels.py` behind a name like `cand_03_vec4_loads`, keeping a non-Metal fallback.
   - Run `uv run mlx-kda verify examples/[TASK_NAME]`. All five gates must pass before you time anything.
   - Run `uv run mlx-kda profile examples/[TASK_NAME] --json --out runs/[TASK_NAME]-cand_NN.json`. Read the cold number first. A warm number above the DRAM roofline means the inputs sat in the SLC.
   - Append one JSON line to `candidates.jsonl` and one row per workload to `benchmark.csv`, including rejected candidates and the reason.
   - Only one benchmark runs on the GPU at a time. The profiler takes the lock for you; do not start a second one in another terminal.

6. Promote. A candidate wins only if it passes all five gates and beats the baseline on cold latency for every non-holdout workload without regressing the holdout shapes by more than 5%. Write the result table and the diagnosis into `README.md`.

7. Ship. Produce `upstream_mlx_lm.patch` as a clean unified diff against the upstream file, and, if asked, export a Hugging Face `kernels` repo with `uv run mlx-kda export-hf examples/[TASK_NAME] dist/[TASK_NAME]` (see `docs/huggingface-export.md`).

Rules
- Measure on the real GPU. Do not quote speedups you did not measure in this session.
- Keep each benchmark burst short (about 1.5 s) and run on AC power with Low Power Mode off.
- Never relax the reference, the tolerance or the workload list to make a candidate pass. If a gate fails, fix the kernel or reject it.
- Do not use `compile_options={"math_mode": "fast"}` on kernels that see `-inf` or NaN unless gate 4 passes with it.
