<p align="center">
  <img src="assets/logo.svg" alt="mlx-kda logo and 5-gate verification mark" width="100%" />
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/rachittshah/mlx-kda/blob/main/notebooks/mlx_kda_colab_demo.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" /></a>
  <a href="https://github.com/rachittshah/mlx-kda/actions/workflows/ci.yml"><img src="https://github.com/rachittshah/mlx-kda/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT" /></a>
  <a href="https://github.com/ml-explore/mlx"><img src="https://img.shields.io/badge/MLX-0.32.5-black.svg" alt="MLX 0.32.5" /></a>
  <a href="https://github.com/ml-explore/mlx-lm"><img src="https://img.shields.io/badge/mlx--lm-0.32.2-black.svg" alt="mlx-lm 0.32.2" /></a>
  <a href="#apple-silicon-kernel-wishlist"><img src="https://img.shields.io/badge/Apple%20Silicon-M1%20to%20M5-555.svg" alt="Apple Silicon M1 to M5" /></a>
</p>

![mlx-kda 3D Apple Silicon metrology rig](assets/agx-rig-3d.jpg)

mlx-kda gives coding agents what they need to write faster Metal kernels for MLX on Apple Silicon: a profiler that talks directly to Metal and IOKit without the 30 GB Xcode install, timing that separates cache-warm runs from DRAM-cold runs, and a five-gate verifier that rejects kernels that cheat. The workflow adapts [NVlabs/kda](https://github.com/NVlabs/kda) to unified memory Macs, where a 36 MB system level cache (SLC) makes naive benchmarks lie. The verifier and benchmark explorer also run on Linux and Google Colab.

![mlx-kda kernel verification rig and headline speedups on Apple M4 Max](assets/hero-agx-bench.svg)

## What this does in plain English

If you ask an AI coding agent to optimize a GPU kernel on a Mac today, two things usually go wrong:

1. The agent times an 8 MB tensor in a `for` loop. Because an M4 Max has a 36 MB system level cache, that 8 MB tensor never leaves the cache after iteration one. The agent reports 273 GB/s and declares victory, even though real model inference streams fresh tensors from DRAM at 129 GB/s (a 2.12x illusion).
2. The agent cuts corners that standard unit tests miss: downcasting a `float32` state gate to `bfloat16`, reading 2x past a half-precision buffer with `float4*`, returning `NaN` when an attention mask passes `-inf`, or packing 4-bit weights in a way that silently alters prefill `qmm` tiling.

![Naive agent benchmark in the 36 MB SLC cache versus mlx-kda DRAM-cold ring and 5-gate audit](assets/slc-mirage-meme.jpg)

mlx-kda closes both escape hatches. Every candidate kernel has to clear five correctness gates on unseen seeds before the timer starts, every benchmark rotates through at least 192 MiB of distinct buffers (more than 5x the SLC) alongside warm timing, and a second model family audits the diff adversarially before merge.

We ran this loop on four Metal kernels from `ml-explore/mlx-lm`. Claude Opus and Fable drafted the Metal shaders; Gemini 4 Neon audited every branch before merge and caught real defects in all five branches.

![Six-stage mlx-kda verification and profiling loop](assets/agent-loop.svg)

## Results on one M4 Max

All numbers come from one machine: Apple M4 Max (32-core GPU, 36 GB, `applegpu_g16s`, MLX 0.32.5, mlx-lm 0.32.2), on battery in low power mode, December 8, 2026, with every run serialized inside `gpu_benchmark_lock()`. **Warm** reuses the same input buffers in the 36 MB SLC. **Cold** walks a ring of distinct buffers of at least 192 MiB so every call reads DRAM. The baseline is always the verbatim `mlx-lm` Metal kernel (`0.32.2` for `gated_delta` and `qwen3_5`; `main` at `3c5fda5` for `deepseek_v41` and `kimi_k3`), never a Python loop.

### A. Frontier `mlx-lm` Metal kernels

| Kernel (`mlx-lm` file) | Workload | Warm: stock -> ours (us) | Warm speedup | Cold: stock -> ours (us) | Cold speedup | Max error vs oracle |
|---|---|---:|---:|---:|---:|---:|
| DeepSeek-V4.1 `sinkhorn` (`models/deepseek_v41/kernels.py`) | `HC4_N16384_IT20` prefill | 208.47 -> 6.68 | **31.23x** | 214.19 -> 6.85 | **31.26x** | 2.98e-07 (FP32) |
| DeepSeek-V4.1 `sinkhorn` | `HC4_N1_IT20` decode | 4.84 -> 4.01 | 1.21x | 5.38 -> 4.44 | 1.21x | 5.96e-08 (FP32) |
| Vector-gated DeltaNet / KDA (`models/gated_delta.py`) | `B1 T256 Hv16 Dk128 Dv128`, bf16 | 517.11 -> 178.23 | **2.90x** | 383.92 -> 184.84 | **2.08x** | y 2.40e-4, state 1.04e-7 (FP64) |
| Kimi-K3 `attn_res_combine` (`models/kimi_k3/kernels.py`) | `K16 N128 D7168`, bf16 | 115.35 -> 72.45 | **1.59x** | 250.21 -> 166.02 | **1.51x** | 1.56e-2 bf16 (FP32) |
| Qwen3.5 fused conv1d + SiLU + QK norm (`models/qwen3_5.py`) | 4B/9B prefill, `S=512 Hv=32` | 433.4 -> 107.0 | **4.05x** | 326.4 -> 87.2 | **3.74x** | bf16 bit-exact vs stock MLX |

The sinkhorn prefill, DeltaNet and Kimi rows are equal-iteration two-way re-measures from the independent audits, and we quote those lower numbers rather than the higher full-sweep figures (such as 3.05x warm / 2.14x cold in DeltaNet's CSV). The Qwen3.5 isolated kernel row uses `mlx-kda profile`'s 160 MiB cold ring. Sinkhorn wins on all 38 measured workload and cache rows (1.17x to 31.18x in the sweep). Full tables, including rows that did not improve, live in each example folder: [sinkhorn](examples/deepseek_v41_sinkhorn/README.md), [DeltaNet](examples/gated_delta_kda/README.md), [Kimi-K3](examples/kimi_k3_attn_res/README.md), and [Qwen3.5](examples/qwen35_fast_1_9b/README.md).

### B. Qwen3.5 end to end, 4-bit, fast 1-4B and efficient 4-9B

`patch_qwen35_model(model)` swaps in the fused GatedDeltaNet kernels and packs the four GDN input projections into one weight. Prompt 512 tokens, 128 generated tokens, 3 interleaved rounds:

| Tier | Model | Weights | Decode tok/s: stock -> patched | Prefill tok/s: stock -> patched | Greedy match (128 tokens) | Max logit / cache diff |
|---|---|---:|---:|---:|---:|---:|
| 1-4B | `Qwen3.5-0.8B-4bit` | 0.42 GB | 259.2 -> **290.6 (1.12x)** | 3076.6 -> 3139.9 (1.02x) | 100.0% | 0.0 / 0.0 |
| 1-4B | `Qwen3.5-2B-4bit` | 1.06 GB | 149.1 -> **153.3 (1.03x)** | 1571.3 -> 1486.3 | 100.0% | 0.0 / 0.0 |
| 1-4B | `Qwen3.5-4B-4bit` | 2.37 GB | 59.1 -> **62.5 (1.06x)** | 606.9 -> 541.5 | 100.0% | 0.0 / 0.0 |
| 4-9B | `Qwen3.5-9B-4bit` | 5.04 GB | 33.2 -> **33.4 (1.01x)** | 303.0 -> 306.1 (1.01x) | 100.0% | 0.0 / 0.0 |

Outputs match stock `mlx-lm` bit for bit: identical logits, identical conv and recurrent cache states, and identical greedy tokens. The 0.42 GB checkpoint gains 12% end to end because small-model decode is bound by kernel dispatch overhead and the patch removes roughly 200 launches per token. At 2.37 GB and above, streaming MLP and `lm_head` weights from DRAM accounts for 85 to 90% of token time, so the GDN blocks run 1.19x to 1.43x faster while total model tok/s moves only slightly. Prefill on 2B and 4B is slightly slower in this battery run and is reported as measured.

![Measured speedups over stock mlx-lm](assets/frontier-speedups.svg)

### C. Where each kernel moves on the M4 Max roofline

Plotting minimal algorithmic FLOPs and DRAM bytes against measured DRAM-cold latency shows why each kernel improved:

- Kimi-K3 `attn_res_combine` (`1.8 FLOP/B`) sits deep in the DRAM-bandwidth regime. Keeping `raw` in registers for a single pass lifts effective DRAM bandwidth from 132 GB/s to 199 GB/s (1.51x cold).
- Qwen3.5 `conv1d + SiLU + QK norm` (`3.4 FLOP/B`) folds 11 small memory-and-dispatch steps into one launch, climbing from 0.18 to 0.67 TFLOP/s (3.74x cold).
- DeepSeek-V4.1 `sinkhorn` (`11.4 FLOP/B`) was stuck at 0.11 TFLOP/s because a runtime ternary index spilled `float m[HC * HC]` to thread stack memory. Static pass unrolling in registers plus one `fast::divide` reciprocal per sum jumps 31.26x to 3.48 TFLOP/s, close to the 410 GB/s DRAM roof.
- Vector-gated DeltaNet (`81.3 FLOP/B`, right of the 35.9 FLOP/B ridge point) tiles 4 value rows across 16 simdgroup lanes in registers, cutting `q/k/g` reloads by 8x and lifting throughput from 1.22 to 2.54 TFLOP/s (2.08x cold, 2.90x warm).

![Apple M4 Max DRAM-cold roofline trajectories](assets/m4max-roofline.svg)

## Five traps the verifier and the cross-model audit caught

![The SLC cache mirage and five bugs caught before merge](assets/slc-and-sabotage-catches.svg)

1. The 36 MB SLC mirage. A sum kernel over an 8 MiB input reads 273.3 GB/s warm and 128.9 GB/s cold, overstating DRAM throughput by 2.12x (1.60x at 16 MiB; 1.36x at 24 MiB). An early sinkhorn benchmark allocated 1 MiB and 32 MiB rings for its two smallest workloads, which still fit inside the SLC. Every cold ring now allocates at least 192 MiB of distinct buffers.
2. Stock `gated_delta` fights itself for cache banks. Prefill at `T=256` runs slower warm (517.99 us in `benchmark.csv`, 517.11 us in the audit run) than cold (388.66 us / 383.92 us). Launching 128 simdgroups that all hammer the same `q`, `k` and `g` cache lines triggers L2 and SLC bank contention; register tiling across four value rows removes that bottleneck.
3. Gate 4 initially let a `-inf -> NaN` fast-math kernel slip through. Comparing only finite reference entries allowed NaN where the FP32 oracle was `-inf`. Tightening Gate 4 (`0a6c108`) immediately caught an `exp(A_log) = inf` times `softplus(...) = 0` corner in the Qwen3.5 kernel, which is now guarded.
4. Two silent dtype bugs. The DeltaNet wrapper cast a `float32` `beta` down to `bf16`, inflating final-state error by about 12,000x (1.31e-7 to 1.59e-3). The Kimi-K3 draft cast `bf16` weights to `float4*` (3.02 max error and a 2x out-of-bounds read) and returned NaN on mixed `raw` / `partial_sum` dtypes. Both now match upstream behavior.
5. 4-bit quantized prefill drift. Packing four Qwen3.5 GDN projections into one quantized matrix changed MLX's tiled `qmm` reduction order at prefill, causing 5.59 logit drift (46.1% greedy match on 0.8B) while a test fixture hid it behind `fuse_projections=False`. Switching to one fused `qmv` at decode (`B*S <= 4`) and zero-copy row slices at prefill restored 100.0% greedy parity and 0.0 logit difference across all four checkpoints.

## Quickstart

```bash
git clone https://github.com/rachittshah/mlx-kda && cd mlx-kda
uv sync
uv run mlx-kda hardware --overhead
```

`mlx-kda hardware --overhead` compiles `src/mlx_kda/_metal_ext.mm` on first run via `clang++` and prints your Apple GPU architecture, exact core count via IOKit `IOAccelerator`, DRAM ceiling, SLC size, and empty-dispatch floor (`2.50 us` `MTLCommandBuffer` GPU timestamps and `2.54 us` `MTLCounterSampleBuffer` on our M4 Max).

Run the five-gate verifier, profile warm vs DRAM-cold against the chip roofline, export a Hugging Face `kernels` package, or link the agent skills:

```bash
uv run mlx-kda verify examples/deepseek_v41_sinkhorn
uv run mlx-kda profile examples/gated_delta_kda
uv run mlx-kda export-hf examples/deepseek_v41_sinkhorn dist/deepseek_v41_sinkhorn
./scripts/install_skills.sh
```

On Linux or without a Mac, open the [Google Colab notebook](https://colab.research.google.com/github/rachittshah/mlx-kda/blob/main/notebooks/mlx_kda_colab_demo.ipynb). It installs `mlx[cuda12]` or `mlx[cpu]`, runs the five-gate verifier against the FP32 references, and explores the recorded M4 Max benchmark tables.

## Architecture

### Approach A: agent skills and task contracts

Two installable skills under [`skills/`](skills) teach Claude Code, Codex, and Antigravity the full optimization loop:

- [`metal-profile-skill`](skills/metal-profile-skill/SKILL.md) covers hardware counters, warm vs DRAM-cold benchmarking, and roofline diagnosis tags (`SLC_CACHE_MIRAGE`, `UNDER_OCCUPIED_GRID`, `DISPATCH_OVERHEAD_BOUND`), the Apple Silicon counterpart to `mit-han-lab/ncu-report-skill`.
- [`mlx-kernel-wiki`](skills/mlx-kernel-wiki/SKILL.md) documents tested `mx.fast.metal_kernel` patterns on Apple AGX GPUs (`simd_shuffle_xor`, register tiling, `packed_bfloat4` / 16-byte vector loads, Dynamic Caching threadgroup sizing, and allocator traps).

Each task lives in an isolated `examples/<task>/` package with `task.py`, `docs/draft.md`, `docs/plan.md`, `candidates.jsonl`, `benchmark.csv`, unit tests, and an `upstream_mlx_lm.patch`, following [docs/agent-flow.md](docs/agent-flow.md).

### Approach B: zero-Xcode Metal profiler and five-gate verifier

`src/mlx_kda/_metal_ext.mm` bridges Python to `Metal.framework` and `IOKit.framework` through `ctypes`. It introspects compiled MSL pipelines (`maxTotalThreadsPerThreadgroup`, `threadExecutionWidth`, `staticThreadgroupMemoryLength`) and reads GPU hardware counter timestamps without Xcode or `xctrace` permissions (and `mlx-kda gputrace` parses `.gputrace` bundles headlessly when Xcode captures exist).

`mlx-kda verify` blocks profiling until a candidate passes five gates:
1. Multi-seed accuracy across standard and held-out shapes against an FP32 oracle.
2. Non-contiguous, transposed, and strided input views.
3. NaN-filled guard pages before and after buffers to catch out-of-bounds reads and writes.
4. Zeros, subnormals, large magnitudes, and `-inf` masks.
5. Bitwise determinism across repeated dispatches.

`mlx-kda export-hf` packages verified kernels into a `build/mlx-metal/` layout compatible with `kernels.get_local_kernel` from Hugging Face `kernels` (see [docs/huggingface-export.md](docs/huggingface-export.md)).

## Apple Silicon kernel wishlist

Anyone with an M1 to M5 Mac can request a bottleneck kernel or submit an optimized candidate:

- Request a kernel via the [wishlist issue form](https://github.com/rachittshah/mlx-kda/issues/new?template=wishlist.yml) with your chip SKU, GPU core count, `mlx-lm` model layer, shapes, and baseline snippet.
- Race a kernel by running `uv run mlx-kda init <name> --dir examples`, passing all five `mlx-kda verify` gates, and posting `mlx-kda profile --json` alongside `mlx-kda hardware` (since a 40-core M4 Max at 546 GB/s and a 32-core M4 Max at 410 GB/s have different rooflines).
- Open a pull request with one directory under `examples/` using [CONTRIBUTING.md](CONTRIBUTING.md). Merges require DRAM-cold speedups across non-holdout workloads; warm-only wins do not qualify.

## Repository layout

| Path | Contents |
|---|---|
| [`src/mlx_kda/`](src/mlx_kda) | CLI, Objective-C++ Metal/IOKit probe, hardware table, warm/cold harness, roofline analyzer, 5-gate verifier, `.gputrace` inspector, HF exporter |
| [`examples/`](examples) | Four frontier kernel suites (`deepseek_v41_sinkhorn`, `gated_delta_kda`, `kimi_k3_attn_res`, `qwen35_fast_1_9b`) with baselines, candidate logs, CSVs, tests, and upstream patches |
| [`skills/`](skills) | `metal-profile-skill` and `mlx-kernel-wiki` for Claude Code, Codex, and Antigravity |
| [`notebooks/`](notebooks) | Cross-platform Google Colab and Apple Silicon demo notebook |
| [`assets/`](assets) | 3D hardware rig render, developer comic explainer, logo, and six deterministic data-driven SVGs built by `scripts/build_figures.py` |
| [`docs/`](docs) | Agent workflow specification, Hugging Face `kernels` export guide, and [cross-model audit measurements](docs/audit-measurements.md) |

## Reproducibility and data provenance

Every number in this README and in `assets/*.svg` traces to `examples/*/benchmark.csv`, `examples/*/README.md`, or [docs/audit-measurements.md](docs/audit-measurements.md) (which records the equal-iteration re-measures and SLC probes from audit commits `0a6c108`, `9963f8c`, `b1cce62`, and `9cf467b`). Run `uv run python scripts/build_figures.py --check` to verify that every SVG matches the source data with zero label collisions. Measurements were taken on a single M4 Max on battery power; expect higher absolute clocks on AC power and different bandwidth ceilings across M1-M5 SKUs.

## Credits and license

Baseline kernels in `examples/` derive from [ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm) (MIT License, Apple Inc.). The task-contract workflow takes inspiration from [NVlabs/kda](https://github.com/NVlabs/kda) and [mit-han-lab/ncu-report-skill](https://github.com/mit-han-lab/ncu-report-skill), with zero code copied from either; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Released under the [MIT License](LICENSE).
