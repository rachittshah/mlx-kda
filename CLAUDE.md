# CLAUDE.md

Instructions for coding agents (Claude Code, Codex, Antigravity) working in this repo. Read this before you edit anything.

## What this repo is

`mlx-kda` helps agents write and verify faster MLX kernels on Apple Silicon (M1 to M5). It has three parts:

- `src/mlx_kda/`: the Python package and the `mlx-kda` CLI. It reads the GPU through Metal and IOKit without Xcode, times kernels SLC-warm and DRAM-cold, runs five correctness gates, and exports to the Hugging Face `kernels` format.
- `skills/`: two agent skills. `metal-profile-skill` teaches measurement and diagnosis. `mlx-kernel-wiki` holds working `mx.fast.metal_kernel` patterns and the benchmark traps to avoid.
- `examples/`: finished kernel tasks, each with its baseline, candidates, benchmark table and tests.

## Setup

```bash
uv sync                        # never use bare pip
uv run mlx-kda hardware        # chip, GPU cores, DRAM peak, SLC estimate
scripts/install_skills.sh      # link both skills into ~/.claude/skills and ~/.agents/skills
```

## How to work on a kernel

Follow [prompts/basic-flow.md](prompts/basic-flow.md) and [docs/agent-flow.md](docs/agent-flow.md). In short:

1. Work inside one `examples/<task>/` folder. Do not edit `src/mlx_kda/` while doing kernel work.
2. Write `docs/draft.md` and `docs/plan.md` before kernel code. Show the plan to the human.
3. Every candidate goes through `uv run mlx-kda verify examples/<task>` (five gates) before `uv run mlx-kda profile examples/<task> --json`.
4. Log every candidate, including failures, in `candidates.jsonl` and `benchmark.csv`.
5. Promote only on DRAM-cold wins across all non-holdout workloads.

## Rules that cause rejected work

- Measure on the real GPU in this session. Never paste numbers from memory, from another machine, or from a different chip SKU.
- Wrap any GPU timing you write yourself in `with mlx_kda.lock.gpu_benchmark_lock():`. Several agents share one GPU; overlapping benchmarks corrupt each other's numbers.
- Never loosen the reference, the tolerances or the workload list to get a candidate through a gate. Never silently fall back to the baseline inside a candidate on some shapes while reporting a speedup.
- Compare against the real upstream implementation (the `mlx-lm` Metal kernel or `mx.compile` reference), not a Python loop.
- SLC-cold rings must hold distinct buffers. `[x] * 64` is one buffer repeated 64 times and stays in the SLC.
- Do not set `compile_options={"math_mode": "fast"}` on code that sees `-inf` or NaN unless gate 4 passes with it.

## Repo hygiene

- Run `uv run python scripts/hygiene_check.py` before every commit. It rejects local user paths, emails, API keys and AI attribution lines in commit messages.
- No `Co-Authored-By` or "Generated with" lines in commits. Commits read as written by the human who merges them.
- Do not push. A human reviews and pushes.
- Docs follow plain English: active voice, real numbers, no em dashes, no filler words. Run `rg '\x{2014}' skills prompts docs` before committing docs; it should print nothing.

## Useful commands

```bash
uv run pytest                                        # all tests
uv run mlx-kda verify examples/<task> --json         # five gates
uv run mlx-kda profile examples/<task> --json --out runs/<task>.json
uv run mlx-kda leaderboard runs/                     # compare saved profiles
uv run mlx-kda export-hf examples/<task> dist/<task> # Hugging Face kernels layout
scripts/install_skills.sh --check                    # are the skills installed?
```
