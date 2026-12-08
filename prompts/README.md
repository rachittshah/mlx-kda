# Prompts

These files are starting prompts for coding agents. Each one fills a gap the skills cannot: the skills teach how to measure and how to write Metal, while a prompt tells the agent which kernel, which chip and which shapes matter today.

| File | Use it when |
| --- | --- |
| [basic-flow.md](basic-flow.md) | You have one kernel in `mlx-lm` (or your own MLX code) and want a verified, faster version with a measured cold speedup. |

## How to fill a prompt

Replace every `[BRACKETED]` field before you paste. The fields that matter most:

- The chip and GPU core count. A 32-core and a 40-core M4 Max have different DRAM peaks (410 versus 546 GB/s), so a roofline percentage means nothing without the SKU. `uv run mlx-kda hardware` prints it.
- The workloads. Give decode and prefill shapes separately, since decode kernels on Apple Silicon often launch fewer threadgroups than the GPU has cores. Add one holdout shape that is not a power of two (for example `D=4100` next to `D=4096`) so the agent cannot hardcode sizes.
- The correctness bar. State the tolerance against a float32 reference and any special values (masked `-inf`, all-zero rows) the kernel must handle.

## Context you can add

The agent reads `CLAUDE.md` at the repo root for project rules. Typical `mlx-lm 0.32.2` targets include GatedDeltaNet layers (`Qwen3.5-2B/4B/9B`, `kev-9b`, `Kimi-Linear`), attention residual combines (`Kimi-K3`), Sinkhorn routing (`DeepSeek-V4.1`), MoE blocks (`Qwen4-35B-A3B`), and compact edge models (`Gemma-4-E2B/E4B`). If the kernel came from a wishlist issue, paste the issue link and the baseline snippet into the prompt too. If you have a `.gputrace` capture from Xcode or `MTL_CAPTURE_ENABLED=1`, tell the agent where it is; `metal-profile-skill` covers how to read it without opening Xcode.

## Writing a new prompt

Keep prompts short and specific to one job. Put general knowledge (hardware facts, MSL idioms, profiling method) into the skills under `skills/` so every prompt benefits. A new prompt should still produce the same artifacts as the basic flow: `docs/draft.md`, `docs/plan.md`, `candidates.jsonl`, `benchmark.csv` and a README with measured numbers.
