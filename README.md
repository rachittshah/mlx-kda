# mlx-kda

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rachittshah/mlx-kda/blob/main/notebooks/mlx_kda_colab_demo.ipynb)
[![CI](https://github.com/rachittshah/mlx-kda/actions/workflows/ci.yml/badge.svg)](https://github.com/rachittshah/mlx-kda/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![MLX 0.32.5](https://img.shields.io/badge/MLX-0.32.5-black.svg)](https://github.com/ml-explore/mlx)
[![mlx-lm 0.32.2](https://img.shields.io/badge/mlx--lm-0.32.2-black.svg)](https://github.com/ml-explore/mlx-lm)
[![Apple Silicon M1 to M5](https://img.shields.io/badge/Apple%20Silicon-M1%20to%20M5-555.svg)](#apple-silicon-kernel-wishlist)

![mlx-kda kernel verification rig on Apple M4 Max](assets/hero-agx-bench.svg)

mlx-kda gives coding agents what they need to write faster Metal kernels for MLX: a profiler that talks to the GPU through Metal and IOKit, timing that separates cache-warm from DRAM-cold runs, and a five-gate verifier that rejects kernels that cheat. The workflow follows [NVlabs/kda](https://github.com/NVlabs/kda) and adapts it to Apple Silicon, where the CPU and GPU share one memory bus and a 36 MB system level cache (SLC) can make a slow kernel look fast. You do not need the 30 GB Xcode install: `uv sync` and a Mac are enough, and the verifier also runs on Linux and Google Colab.

We used it to speed up four kernels that ship in `ml-explore/mlx-lm` today. Claude Opus and Fable wrote the candidates, and a Gemini 4 Neon agent audited every branch before it merged. That audit found a real bug in all five branches, and the [five traps](#five-traps-the-verifier-and-the-cross-model-audit-caught) section lists the worst of them.

## Results on one M4 Max

All numbers come from one machine: Apple M4 Max (32-core GPU, 36 GB, `applegpu_g16s`, MLX 0.32.5, mlx-lm 0.32.2), on battery in low power mode, December 8, 2026, with every run inside `gpu_benchmark_lock()`. **Warm** reuses the same input buffers, so they sit in the 36 MB SLC. **Cold** walks a ring of distinct buffers of at least 192 MiB, more than 5x the SLC, so every call reads DRAM. The baseline is always the verbatim `mlx-lm` Metal kernel (`0.32.2` for `gated_delta` and `qwen3_5`; `main` `3c5fda5` for `deepseek_v41` and `kimi_k3`), never a Python loop.

### A. Frontier `mlx-lm` Metal kernels

| Kernel (`mlx-lm` file) | Workload | Warm: stock -> ours (us) | Warm speedup | Cold: stock -> ours (us) | Cold speedup | Max error vs oracle |
|---|---|---:|---:|---:|---:|---:|
| DeepSeek-V4.1 `sinkhorn` (`models/deepseek_v41/kernels.py`) | `HC4_N16384_IT20` prefill | 208.47 -> 6.68 | **31.23x** | 214.19 -> 6.85 | **31.26x** | 2.98e-07 (FP32) |
| DeepSeek-V4.1 `sinkhorn` | `HC4_N1_IT20` decode | 4.84 -> 4.01 | 1.21x | 5.38 -> 4.44 | 1.21x | 5.96e-08 (FP32) |
| Vector-gated DeltaNet / KDA (`models/gated_delta.py`) | `B1 T256 Hv16 Dk128 Dv128`, bf16 | 517.11 -> 178.23 | **2.90x** | 383.92 -> 184.84 | **2.08x** | y 2.40e-4, state 1.04e-7 (FP64) |
| Kimi-K3 `attn_res_combine` (`models/kimi_k3/kernels.py`) | `K16 N128 D7168`, bf16 | 115.35 -> 72.45 | **1.59x** | 250.21 -> 166.02 | **1.51x** | 1.56e-2 bf16 (FP32) |
| Qwen3.5 fused conv1d + SiLU + QK norm (`models/qwen3_5.py`) | 4B/9B prefill, `S=512 Hv=32` | 433.4 -> 107.0 | **4.05x** | 326.4 -> 87.2 | **3.74x** | bf16 bit-exact vs stock MLX |

The sinkhorn prefill, DeltaNet and Kimi rows are equal-iteration two-way re-measures from the Neon audits. They are a little lower than the full sweeps in each `benchmark.csv` (for example 3.05x warm / 2.14x cold for DeltaNet), and we quote the lower pair. The Qwen3.5 kernel row comes from `mlx-kda profile`, whose cold ring is 160 MiB. Sinkhorn is faster on all 38 measured workload and cache rows (1.17x to 31.18x in the sweep). Each example README has the full table, including the rows that did not improve: [sinkhorn](examples/deepseek_v41_sinkhorn/README.md), [DeltaNet](examples/gated_delta_kda/README.md), [Kimi-K3](examples/kimi_k3_attn_res/README.md), [Qwen3.5](examples/qwen35_fast_1_9b/README.md).

### B. Qwen3.5 end to end, 4-bit, fast 1-4B and efficient 4-9B

`patch_qwen35_model(model)` swaps in the fused GatedDeltaNet kernels and packs the four GDN input projections into one weight. Prompt 512 tokens, 128 generated tokens, 3 interleaved rounds.

| Tier | Model | Weights | Decode tok/s: stock -> patched | Prefill tok/s: stock -> patched | Greedy match (128 tokens) | Max logit / cache diff |
|---|---|---:|---:|---:|---:|---:|
| 1-4B | `Qwen3.5-0.8B-4bit` | 0.42 GB | 259.2 -> **290.6 (1.12x)** | 3076.6 -> 3139.9 (1.02x) | 100.0% | 0.0 / 0.0 |
| 1-4B | `Qwen3.5-2B-4bit` | 1.06 GB | 149.1 -> **153.3 (1.03x)** | 1571.3 -> 1486.3 | 100.0% | 0.0 / 0.0 |
| 1-4B | `Qwen3.5-4B-4bit` | 2.37 GB | 59.1 -> **62.5 (1.06x)** | 606.9 -> 541.5 | 100.0% | 0.0 / 0.0 |
| 4-9B | `Qwen3.5-9B-4bit` | 5.04 GB | 33.2 -> **33.4 (1.01x)** | 303.0 -> 306.1 (1.01x) | 100.0% | 0.0 / 0.0 |

The output is bit-identical to stock `mlx-lm`: same logits, same conv and recurrent cache, same greedy tokens. The small model gains the most because a 0.42 GB model is bound by kernel launches, and the patch removes about 200 of them per token. At 2.37 GB and up, every token streams the MLP and `lm_head` weights from DRAM, which is 85 to 90% of token time, so the GDN blocks run 1.19x to 1.43x faster while the whole model barely moves. Prefill on 2B and 4B is slightly slower in this run, and we report it as measured.

![Measured speedups over stock mlx-lm](assets/frontier-speedups.svg)

## Five traps the verifier and the cross-model audit caught

![The SLC cache mirage and five bugs caught before merge](assets/slc-and-sabotage-catches.svg)

1. The 36 MB SLC mirage. A sum kernel over an 8 MiB input reads 273.3 GB/s warm and 128.9 GB/s cold, so a warm-only benchmark overstates it by 2.12x. At 16 MiB the gap is 1.60x, and at 24 MiB it is 1.36x. The first sinkhorn benchmark had this bug in its "cold" path: its ring held 1 MiB and 32 MiB for the two smallest workloads, which still fit in the SLC. The audit forced every cold ring to at least 192 MiB of distinct buffers.
2. Stock `gated_delta` fights itself for cache banks. Its prefill at `T=256` runs slower warm (517.99 us) than cold (388.66 us) in `benchmark.csv` (517.11 vs 383.92 us in the audit run). Pipelined calls hit the same `q`, `k` and `g` cache lines 128 times per head and contend for L2 and SLC banks. The new kernel reuses each load across four value rows in registers and stays faster warm than cold.
3. Gate 4 let a `-inf -> NaN` fast-math kernel through. The first verifier compared only finite reference entries, so a fast-math kernel that returned NaN where the FP32 reference was `-inf` passed. The audit fixed the gate (commit `0a6c108`). The fixed gate then failed the Qwen3.5 kernel on `exp(A_log) = inf` times `softplus(...) = 0`, which is now guarded.
4. Two dtype bugs were silent. The DeltaNet wrapper cast a `float32` `beta` to `bf16`, which raised final-state error from 1.31e-7 to 1.59e-3, about 12,000x, and the original tests did not catch it. The Kimi-K3 kernel cast `bf16` weights to `float4*`, which gave an error of 3.02 and read up to twice the buffer's size, and it returned NaN when `raw` and `partial_sum` had different dtypes. Both now match upstream.
5. The 4-bit prefill drifted. Packing the four GDN projections into one quantized matrix changed MLX's tiled `qmm` schedule at prefill. Logits drifted by up to 5.59 and greedy match on 0.8B fell to 46.1%, and the original tests hid it by forcing the unfused path. The fix runs one fused `qmv` at decode (`B*S <= 4`) and zero-copy row slices of the same weight at prefill. All four checkpoints now match stock exactly.

## Quickstart

```bash
uv sync
uv run mlx-kda hardware --overhead
```

The second command prints the chip, GPU core count, DRAM peak, SLC size and the empty-dispatch floor measured with `MTLCommandBuffer` GPU timestamps and `MTLCounterSampleBuffer` (median 2.50 us and 2.54 us on our M4 Max in the audit run). Then try the examples and install the agent skills:

```bash
uv run mlx-kda verify examples/deepseek_v41_sinkhorn   # five gates, about a second
uv run mlx-kda profile examples/gated_delta_kda        # warm and cold latency, roofline, diagnosis tags
./scripts/install_skills.sh                            # link both skills into ~/.claude/skills and ~/.agents/skills
```

If you do not have a Mac, open the [Colab notebook](https://colab.research.google.com/github/rachittshah/mlx-kda/blob/main/notebooks/mlx_kda_colab_demo.ipynb). It installs `mlx[cuda12]` or `mlx[cpu]`, runs the verifier against the FP32 references, and reads the recorded M4 Max benchmark tables. Metal kernels and the native profiler need Apple Silicon and are skipped on Linux.

## How it works

### Approach A: agent skills

Two skills under [`skills/`](skills) teach an agent the loop. [`metal-profile-skill`](skills/metal-profile-skill/SKILL.md) covers measurement and diagnosis on Apple GPUs, the Apple Silicon counterpart of `mit-han-lab/ncu-report-skill`. [`mlx-kernel-wiki`](skills/mlx-kernel-wiki/SKILL.md) holds working `mx.fast.metal_kernel` patterns (simdgroup reductions, register tiling, vector loads) and the benchmark traps above. Each task lives in one `examples/<task>/` folder with `docs/draft.md`, `docs/plan.md`, `candidates.jsonl`, `benchmark.csv` and an upstream patch, following [docs/agent-flow.md](docs/agent-flow.md).

### Approach B: a profiler that skips Xcode

`src/mlx_kda/_metal_ext.mm` compiles with `clang++` on first use and loads through `ctypes`. It reads the device and IOKit `IOAccelerator` stats, compiles MSL with `newLibraryWithSource:` to report thread limits and threadgroup memory, and times empty compute passes with `MTLCommandBuffer` GPU timestamps and `MTLCounterSampleBuffer`. On top of that, `mlx-kda profile` times the stock, `mx.compile` reference and candidate functions warm and cold, computes achieved bandwidth against the chip's roofline, and emits tags such as `SLC_CACHE_MIRAGE`, `UNDER_OCCUPIED_GRID` and `DISPATCH_OVERHEAD_BOUND`.

### The five gates

`mlx-kda verify` runs (1) accuracy over several seeds and held-out shapes against an FP32 oracle, (2) strided and transposed input views, (3) NaN-filled canary padding to catch out-of-bounds reads and writes, (4) zeros, huge values and `-inf`, and (5) bitwise determinism across launches. A candidate that fails any gate does not get profiled.

### Shipping a kernel

`mlx-kda export-hf examples/<task> dist/<task>` writes a Hugging Face `kernels` package with a `build/mlx-metal/` variant that `kernels.get_local_kernel` loads (see [docs/huggingface-export.md](docs/huggingface-export.md)). Each example also carries an `upstream_mlx_lm.patch` that applies to `mlx-lm` with `patch -p1`.

## Apple Silicon kernel wishlist

Anyone with an M1 to M5 Mac can ask for a kernel or race one.

- To ask for one, open a [wishlist issue](https://github.com/rachittshah/mlx-kda/issues/new?template=wishlist.yml) with your chip and GPU core count, the `mlx-lm` model and layer where time goes, the shapes, and a baseline that runs in a few seconds.
- To race one, run `uv run mlx-kda init <name> --dir examples`, write the task, and get your candidate through `mlx-kda verify`. Post your `mlx-kda profile --json` numbers with the chip SKU, because a 40-core M4 Max (546 GB/s) and a 32-core one (410 GB/s) give different answers.
- To land one, open a pull request with one folder under `examples/` and the wishlist template. [CONTRIBUTING.md](CONTRIBUTING.md) lists what the folder needs.

We merge on DRAM-cold wins across all non-holdout workloads. Warm-only wins do not count.

## Repository layout

| Path | What is in it |
|---|---|
| [`src/mlx_kda/`](src/mlx_kda) | CLI, native Metal probe, hardware table, warm and cold harness, roofline, verifier, exporter |
| [`examples/`](examples) | The four kernel tasks above, each with baseline, candidates, benchmark, tests and upstream patch |
| [`skills/`](skills) | `metal-profile-skill` and `mlx-kernel-wiki` for Claude Code, Codex and Antigravity |
| [`notebooks/`](notebooks) | The Colab and Apple Silicon demo notebook |
| [`assets/`](assets) | Figures, rebuilt from the benchmark files by `scripts/build_figures.py` |
| [`launch/`](launch) | Upstream `mlx-lm` PR descriptions and launch notes |

## Where the numbers come from

Every figure in this README traces to a file in the repo or to an audit commit. Example tables live in `examples/*/README.md` and `examples/*/benchmark.csv`. The equal-iteration re-measures, the SLC probe and the 2.50 us dispatch floor come from the Gemini 4 Neon audits that gated commits `0a6c108`, `9963f8c`, `b1cce62` and `9cf467b`, and [launch/neon-audit-measurements.md](launch/neon-audit-measurements.md) records each one. `scripts/build_figures.py` reads the CSVs directly, lists every other number with its source, and fails the build if a label overlaps another. Run `uv run python scripts/build_figures.py --check` to confirm the SVGs match the data. These are single-machine results on battery power; expect different absolute numbers on other chips and on AC power.

## Credits and license

Baseline kernels in `examples/` come from [ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm) (MIT, Apple Inc.). The task-contract workflow is inspired by [NVlabs/kda](https://github.com/NVlabs/kda) and [mit-han-lab/ncu-report-skill](https://github.com/mit-han-lab/ncu-report-skill); no code from either is copied. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). mlx-kda is released under the [MIT License](LICENSE).
