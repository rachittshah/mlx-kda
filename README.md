<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
    <img alt="mlx-kda" src="assets/logo-light.svg" height="52">
  </picture>

  <p>
    <a href="https://rachittshah.github.io/mlx-kda/"><b>Website</b></a>
    &nbsp;&middot;&nbsp;
    <a href="#try-it-in-one-line"><b>One-liners</b></a>
    &nbsp;&middot;&nbsp;
    <a href="#benchmarks-on-apple-m4-max"><b>Benchmarks</b></a>
    &nbsp;&middot;&nbsp;
    <a href="#use-the-faster-mlx-lm-kernels-today"><b>Fast mlx-lm</b></a>
    &nbsp;&middot;&nbsp;
    <a href="https://colab.research.google.com/github/rachittshah/mlx-kda/blob/main/notebooks/mlx_kda_colab_demo.ipynb"><b>Colab</b></a>
    &nbsp;&middot;&nbsp;
    <a href="skills/"><b>Agent skills</b></a>
    &nbsp;&middot;&nbsp;
    <a href="https://github.com/rachittshah/mlx-kda/issues/new?template=wishlist.yml"><b>Kernel wishlist</b></a>
  </p>

  <p>
    <a href="https://rachittshah.github.io/mlx-kda/"><img src="https://img.shields.io/badge/docs-rachittshah.github.io%2Fmlx--kda-10b981.svg" alt="Website"></a>
    <a href="https://colab.research.google.com/github/rachittshah/mlx-kda/blob/main/notebooks/mlx_kda_colab_demo.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
    <a href="https://github.com/rachittshah/mlx-kda/actions/workflows/ci.yml"><img src="https://github.com/rachittshah/mlx-kda/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-09090b.svg" alt="License: MIT"></a>
    <a href="https://github.com/ml-explore/mlx"><img src="https://img.shields.io/badge/MLX-0.32.5-09090b.svg" alt="MLX 0.32.5"></a>
    <a href="#apple-silicon-kernel-wishlist"><img src="https://img.shields.io/badge/Apple_Silicon-M1_to_M5-334155.svg" alt="Apple Silicon M1 to M5"></a>
  </p>
</div>

**mlx-kda** is a zero-Xcode Metal GPU profiler, DRAM-cold roofline harness, five-gate correctness verifier, and coding-agent skill pack for writing fast [MLX](https://github.com/ml-explore/mlx) kernels on Apple Silicon.

We built it to push [ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm) Metal kernels closer to the hardware ceiling on M-series Macs without getting fooled by warm-cache benchmarks or broken fast-math shaders: **31.26x** faster DeepSeek-V4.1 Sinkhorn routing, **3.74x** DRAM-cold (**4.05x** warm) Qwen3.5 GatedDeltaNet conv + QK norm, **2.08x** DRAM-cold (**2.90x** warm) vector-gated DeltaNet, and **1.51x** DRAM-cold (**1.59x** warm) Kimi-K3 residual attention combine.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bench-hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/bench-hero-light.svg">
  <img alt="DRAM-cold execution latency vs stock mlx-lm on Apple M4 Max" src="assets/bench-hero-light.svg" width="100%">
</picture>

## Try it in one line

Probe your Mac's exact GPU core count, system level cache (SLC), DRAM bandwidth ceiling, and hardware timestamp dispatch floor without installing Xcode:

```bash
uvx --from "git+https://github.com/rachittshah/mlx-kda" mlx-kda hardware --overhead
```

Run `mlx-lm` right now with all four optimized Metal kernels pre-merged:

```bash
uvx --from "git+https://github.com/rachittshah/mlx-lm@mlx-kda-fast" mlx_lm.generate \
  --model mlx-community/Qwen3.5-0.8B-4bit \
  --prompt "Explain unified memory on Apple Silicon in two sentences."
```

Install the Apple Silicon Metal profiling and kernel wiki skills into Claude Code, Codex, Cursor, or Antigravity:

```bash
curl -fsSL https://raw.githubusercontent.com/rachittshah/mlx-kda/main/scripts/install_skills.sh | bash
```

Clone, run the five-gate verifier, and benchmark DeepSeek-V4.1 Sinkhorn warm vs DRAM-cold on your own Mac:

```bash
git clone https://github.com/rachittshah/mlx-kda && cd mlx-kda && uv sync
uv run mlx-kda verify examples/deepseek_v41_sinkhorn && uv run mlx-kda profile examples/deepseek_v41_sinkhorn
```

## Why Apple Silicon GPU benchmarks lie

Writing custom `mx.fast.metal_kernel` shaders on unified memory Macs runs into two hardware traps:

1. **The 36 MB SLC cache mirage.** Timing an 8 MB tensor in a `for` loop on an M4 Max keeps the working set inside the 36 MB system level cache. A naive timer reports `273.3 GB/s`, whereas real LLM inference streaming fresh weights and activations from DRAM sustains `128.9 GB/s` (a **2.12x** overstatement). `mlx-kda` pairs cache-warm timing against a rotating ring of at least `192 MiB` of distinct buffers (`>5x` the SLC) so every cold launch hits DRAM.
2. **Launch fragmentation and silent shader defects.** Standard Metal profiling demands a 30 GB Xcode install, and generated MSL routinely slips subtle numerical faults past basic `allclose` tests (`-inf` turning into `NaN`, out-of-bounds vector loads, silent `bf16` downcasts, or 4-bit prefill `qmm` drift). `mlx-kda` compiles a small Objective-C++ `Metal.framework` + `IOKit` bridge via `clang++` on first run and gates every benchmark behind five deterministic checks.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/trace-waterfall-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/trace-waterfall-light.svg">
  <img alt="Metal command stream timeline and 5-gate verification trace" src="assets/trace-waterfall-light.svg" width="100%">
</picture>

## Benchmarks on Apple M4 Max

Measured on an Apple M4 Max (`32-core GPU`, `36 GB`, `applegpu_g16s`, `MLX 0.32.5`, `mlx-lm 0.32.2`, battery power) against the stock `mlx-lm` Metal kernels. **Warm** reuses one buffer set in SLC; **Cold** rotates a `>=192 MiB` buffer ring in DRAM (`160 MiB` for the isolated Qwen3.5 profiler row).

### Kernel speedups over stock `mlx-lm`

| Kernel | Workload | Warm (stock -> ours) | Warm | Cold (stock -> ours) | Cold | Max error vs oracle |
|---|---|---:|---:|---:|---:|---:|
| [DeepSeek-V4.1 `sinkhorn`](examples/deepseek_v41_sinkhorn/README.md) | `HC4_N16384_IT20` prefill | `208.47 -> 6.68 us` | **31.23x** | `214.19 -> 6.85 us` | **31.26x** | `2.98e-7` (FP32) |
| [DeepSeek-V4.1 `sinkhorn`](examples/deepseek_v41_sinkhorn/README.md) | `HC4_N1_IT20` decode | `4.84 -> 4.01 us` | **1.21x** | `5.38 -> 4.44 us` | **1.21x** | `5.96e-8` (FP32) |
| [Qwen3.5 fused conv1d + SiLU + QK norm](examples/qwen35_fast_1_9b/README.md) | 4B/9B prefill, `S=512 Hv=32` | `433.4 -> 107.0 us` | **4.05x** | `326.4 -> 87.2 us` | **3.74x** | bf16 bit-exact |
| [Vector-gated DeltaNet / KDA](examples/gated_delta_kda/README.md) | `B1 T256 Hv16 Dk128 Dv128` bf16 | `517.11 -> 178.23 us` | **2.90x** | `383.92 -> 184.84 us` | **2.08x** | bf16 bit-exact vs unpacked |
| [Kimi-K3 `attn_res_combine`](examples/kimi_k3_attn_res/README.md) | `K16 N128 D7168` bf16 | `115.35 -> 72.45 us` | **1.59x** | `250.21 -> 166.02 us` | **1.51x** | `1.56e-2` bf16 (FP32) |

### End-to-end 4-bit Qwen3.5 inference (`0.8B` to `9B`)

`patch_qwen35_model(model)` swaps in the fused GatedDeltaNet kernels and packs the four GDN input projections (`512`-token prompt, `128` decoded tokens):

| Model | Weights | Decode tok/s (stock -> patched) | Prefill tok/s (stock -> patched) | Greedy token parity | Max logit / cache diff |
|---|---:|---:|---:|---:|---:|
| `Qwen3.5-0.8B-4bit` | 0.42 GB | `259.2 ->` **290.6 (1.12x)** | `3076.6 -> 3139.9 (1.02x)` | **100.0%** (128/128) | `0.0 / 0.0` |
| `Qwen3.5-2B-4bit` | 1.06 GB | `149.1 ->` **153.3 (1.03x)** | `1571.3 -> 1486.3` | **100.0%** (128/128) | `0.0 / 0.0` |
| `Qwen3.5-4B-4bit` | 2.37 GB | `59.1 ->` **62.5 (1.06x)** | `606.9 -> 541.5` | **100.0%** (128/128) | `0.0 / 0.0` |
| `Qwen3.5-9B-4bit` | 5.04 GB | `33.2 ->` **33.4 (1.01x)** | `303.0 -> 306.1 (1.01x)` | **100.0%** (128/128) | `0.0 / 0.0` |

Small models (`0.8B`, `0.42 GB`) are launch-overhead bound at decode, so removing ~200 kernel dispatches per token yields a 12% end-to-end gain. At `4B` and `9B`, streaming quantized MLP and `lm_head` weights from DRAM consumes 85 to 90% of token time, so the GDN layers run `1.19x` to `1.43x` faster while full-model tok/s moves modestly.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/roofline-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/roofline-light.svg">
  <img alt="Apple M4 Max DRAM-cold roofline trajectories" src="assets/roofline-light.svg" width="100%">
</picture>

## Use the faster `mlx-lm` kernels today

### Option 1: Install the all-in-one `mlx-lm` branch

[`rachittshah/mlx-lm@mlx-kda-fast`](https://github.com/rachittshah/mlx-lm/tree/mlx-kda-fast) tracks `ml-explore/mlx-lm` `main` with all four kernels merged and tested:

```bash
uv pip install "git+https://github.com/rachittshah/mlx-lm@mlx-kda-fast"
```

### Option 2: Patch a loaded Qwen3.5 model in Python

```python
from mlx_lm import generate, load
from qwen35_fast_1_9b.patcher import patch_qwen35_model

model, tokenizer = load("mlx-community/Qwen3.5-0.8B-4bit")
patch_qwen35_model(model)
print(generate(model, tokenizer, prompt="Hello from Metal!", max_tokens=64))
```

### Option 3: Individual branches, `.patch` diffs, or Hugging Face `kernels`

Each optimization is isolated on its own branch against `ml-explore/mlx-lm` `main`, carries a self-contained `patch -p1` diff, and exports to Hugging Face `kernels` (`build/mlx-metal/`):

| Kernel | `mlx-lm` target | Live fork branch | Local patch |
|---|---|---|---|
| DeepSeek-V4.1 `sinkhorn` | `mlx_lm/models/deepseek_v41/kernels.py` | [`sinkhorn-register-kernel`](https://github.com/rachittshah/mlx-lm/tree/sinkhorn-register-kernel) | [`examples/deepseek_v41_sinkhorn/upstream_mlx_lm.patch`](examples/deepseek_v41_sinkhorn/upstream_mlx_lm.patch) |
| Vector-gated DeltaNet | `mlx_lm/kernels/gated_delta.py` | [`gated-delta-vector-kernel`](https://github.com/rachittshah/mlx-lm/tree/gated-delta-vector-kernel) | [`examples/gated_delta_kda/upstream_mlx_lm.patch`](examples/gated_delta_kda/upstream_mlx_lm.patch) |
| Kimi-K3 `attn_res_combine` | `mlx_lm/models/kimi_k3/kernels.py` | [`kimi-k3-attn-res-single-pass`](https://github.com/rachittshah/mlx-lm/tree/kimi-k3-attn-res-single-pass) | [`examples/kimi_k3_attn_res/upstream_mlx_lm.patch`](examples/kimi_k3_attn_res/upstream_mlx_lm.patch) |
| Qwen3.5 fused GDN | `mlx_lm/models/qwen3_5/{kernels,layers}.py` | [`qwen35-fused-gdn`](https://github.com/rachittshah/mlx-lm/tree/qwen35-fused-gdn) | [`examples/qwen35_fast_1_9b/upstream_mlx_lm.patch`](examples/qwen35_fast_1_9b/upstream_mlx_lm.patch) |

Export any verified example as a local Hugging Face `kernels` package:

```bash
uv run mlx-kda export-hf examples/deepseek_v41_sinkhorn dist/deepseek_v41_sinkhorn
```

## What is inside `mlx-kda`

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/rig-anatomy-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/rig-anatomy-light.svg">
  <img alt="Precision isometric diagram of the Apple M4 Max DRAM-cold verification rig" src="assets/rig-anatomy-light.svg" width="100%">
</picture>

| Module | What it does |
|---|---|
| [`src/mlx_kda/_metal_ext.mm`](src/mlx_kda/_metal_ext.mm) | Compiles on first use with `clang++` (without Xcode), reads exact GPU core counts via IOKit `IOAccelerator` (`32-core` vs `40-core` M4 Max), inspects MSL `maxTotalThreadsPerThreadgroup` and threadgroup memory, and samples nanosecond `MTLCommandBuffer` and `MTLCounterSampleBuffer` GPU timestamps. |
| [`src/mlx_kda/verify.py`](src/mlx_kda/verify.py) | Blocks timing until a candidate clears five gates against an FP32 oracle: unseen seeds and holdout shapes, strided/transposed views, NaN guard pages before and after buffers, special values (`0`, subnormals, huge magnitudes, `-inf`), and bitwise determinism. |
| [`src/mlx_kda/roofline.py`](src/mlx_kda/roofline.py) | Pairs warm cache timing against a `>=160-192 MiB` rotating DRAM buffer ring and emits diagnosis tags (`SLC_CACHE_MIRAGE`, `DISPATCH_OVERHEAD_BOUND`, `UNDER_OCCUPIED_GRID`, `REGISTER_PRESSURE_RISK`). |
| [`skills/`](skills) | [`metal-profile-skill`](skills/metal-profile-skill/SKILL.md) and [`mlx-kernel-wiki`](skills/mlx-kernel-wiki/SKILL.md) give coding agents tested Apple AGX patterns (`simd_shuffle_xor`, register tiling, `packed_bfloat4` / 16-byte loads, Dynamic Caching occupancy, and unified-memory traps). |
| [`notebooks/mlx_kda_colab_demo.ipynb`](notebooks/mlx_kda_colab_demo.ipynb) | Runs the five-gate verifier on Linux or Google Colab (`mlx[cuda12]` or `mlx[cpu]`) and explores recorded Apple Silicon rooflines when you are away from a Mac. |

## CLI reference

```bash
uv run mlx-kda hardware --overhead                 # GPU cores, DRAM peak, SLC size, timestamp dispatch floor
uv run mlx-kda init my_kernel --dir examples       # scaffold a new kernel task contract and test suite
uv run mlx-kda verify examples/gated_delta_kda     # run all 5 correctness and memory-safety gates
uv run mlx-kda profile examples/gated_delta_kda    # time warm vs DRAM-cold and compute roofline diagnosis
uv run mlx-kda export-hf examples/kimi_k3_attn_res dist/kimi_k3
```

## Apple Silicon kernel wishlist

Have a slow layer in `mlx-lm`, `mlx-vlm`, or your own MLX model on M1, M2, M3, M4, or M5?

1. Open a [kernel wishlist issue](https://github.com/rachittshah/mlx-kda/issues/new?template=wishlist.yml) with your chip SKU, model layer, tensor shapes, and baseline snippet.
2. Or scaffold a task under `examples/`, clear all five `mlx-kda verify` gates, and open a PR following [CONTRIBUTING.md](CONTRIBUTING.md). Merges require DRAM-cold wins across non-holdout workloads (`mlx-kda hardware` + `mlx-kda profile --json` attached).

## Reproducibility and license

Every benchmark number and SVG chart in this repo is generated deterministically from [`examples/*/benchmark.csv`](examples/) and [`docs/audit-measurements.md`](docs/audit-measurements.md) via [`scripts/build_figures.py`](scripts/build_figures.py) (`uv run python scripts/build_figures.py --check`) and [`scripts/build_anatomy_rig.mjs`](scripts/build_anatomy_rig.mjs).

Baseline kernels in `examples/` are adapted from [ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm) (MIT License, Apple Inc.). Workflow inspiration from [NVlabs/kda](https://github.com/NVlabs/kda) and [mit-han-lab/ncu-report-skill](https://github.com/mit-han-lab/ncu-report-skill); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Released under the [MIT License](LICENSE).
