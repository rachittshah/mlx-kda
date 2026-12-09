# PR 04: Qwen3.5 fused GatedDeltaNet step

Suggested PR title:

```text
qwen3_5: fuse the GatedDeltaNet conv1d, SiLU and QK norm steps into one Metal kernel
```

Patch: `examples/qwen35_fast_1_9b/upstream_mlx_lm.patch` (164 lines, applies with `patch -p1 --fuzz=0`).

Two things to do before you file:

1. The patch imports `mlx_lm/models/qwen35_fast_kernels.py` and does not create it. Add that file from `examples/qwen35_fast_1_9b/kernels.py`, as described in this folder's `README.md`.
2. Fill in the two `<...>` placeholders, under "Results" and "Correctness". The end-to-end table below was measured through mlx-kda's patcher, which does more than this patch, so the description asks for a run on the branch itself.

Paste everything below the line into the pull request body.

---

## Summary

This changes the GatedDeltaNet layer's `__call__` in `mlx_lm/models/qwen3_5.py` and adds a new module, `mlx_lm/models/qwen35_fast_kernels.py`, with two fused Metal kernels.

When the fused path is eligible, the layer makes three kernel launches between the input projections and `out_proj`: one fused conv and norm step, the existing `gated_delta_kernel` recurrence, and one fused norm and gate step. When it is not eligible, the current code runs as it does today (the patch moves it under an `else`).

In isolation the fused conv step is 4.05x faster warm and 3.74x faster cold on the 4B/9B prefill shape. The whole-model gain is much smaller: 1.12x decode on Qwen3.5-0.8B-4bit and 1.01x on Qwen3.5-9B-4bit. Outputs are bit-exact against stock on the four 4-bit checkpoints I tested.

The `qwen3_5.py` diff is also available as `examples/qwen35_fast_1_9b/upstream_mlx_lm.patch` in [mlx-kda](https://github.com/rachittshah/mlx-kda).

## Why the stock path is slow

Most blocks in Qwen3.5 are GatedDeltaNet layers. Around the recurrence, each layer builds roughly 11 small dispatches per call: the conv state concatenation, the state roll, the depthwise `conv1d`, SiLU, the channel split, the Q/K RMS norm, the two gate computations and the gated RMS norm.

At decode each of those does little GPU work, so launch overhead dominates the layer.

## What the new kernels do

- `fused_conv1d_silu_qknorm_split` does the conv state concatenation and roll, the depthwise 4-tap `conv1d`, SiLU, the channel split, the head-wise Q/K RMS norm with its scaling, `beta = sigmoid(b)` and `g = exp(-exp(A_log) * softplus(a + dt_bias))` in one launch. It takes `qkv`, `b` and `a` as separate inputs, so nothing is copied to pack them.
- `fused_rmsnorm_silu_gate_split` does the gated RMS norm (`mx.fast.rms_norm` plus `precise_swiglu`) in one launch.
- The recurrence is not changed. The fused path calls the existing `gated_delta_kernel` directly.

## Results

Hardware: Apple M4 Max 32-core GPU, 36 GB, MLX 0.32.5, mlx-lm 0.32.2, battery power.

Warm means the same inputs on every call. Cold means the calls rotate through a ring of distinct buffers. For the isolated kernel numbers the ring is the mlx-kda profiler's 160 MiB ring, which is smaller than the 192 MiB ring used for the other kernels in this series.

Isolated kernel, bfloat16, microseconds per call:

| Workload | Warm stock (us) | Warm fused (us) | Warm speedup | Cold stock (us) | Cold fused (us) | Cold speedup |
|---|---:|---:|---:|---:|---:|---:|
| conv + SiLU + QK norm, 4B/9B prefill (`S = 512, Hv = 32`) | 433.4 | 107.0 | 4.05x | 326.4 | 87.2 | 3.74x |

All GatedDeltaNet layers chained at decode (`S = 1`), total block time against stock:

| Model | 0.8B | 2B | 4B | 9B |
|---|---:|---:|---:|---:|
| GDN block speedup | 1.21x | 1.43x | 1.19x | 1.29x |

End to end on 4-bit checkpoints, with a 512-token prompt, 128 decoded tokens and 3 interleaved rounds:

| Model | Weights (GB) | Decode tok/s, stock -> patched | Prefill tok/s, stock -> patched | Greedy match | Max logit / cache diff |
|---|---:|---|---|---:|---:|
| Qwen3.5-0.8B-4bit | 0.42 | 259.2 -> 290.6 (1.12x) | 3076.6 -> 3139.9 (1.02x) | 100.0% (128/128) | 0.0 / 0.0 |
| Qwen3.5-2B-4bit | 1.06 | 149.1 -> 153.3 (1.03x) | 1571.3 -> 1486.3 (0.95x) | 100.0% | 0.0 / 0.0 |
| Qwen3.5-4B-4bit | 2.37 | 59.1 -> 62.5 (1.06x) | 606.9 -> 541.5 (0.89x) | 100.0% | 0.0 / 0.0 |
| Qwen3.5-9B-4bit | 5.04 | 33.2 -> 33.4 (1.01x) | 303.0 -> 306.1 (1.01x) | 100.0% | 0.0 / 0.0 |

The end-to-end rows were measured with mlx-kda's `patch_qwen35_model`. It installs the same two kernels and also packs the four input projections into one weight, which this pull request does not do. Numbers for this exact branch: `<paste the kernels-only end-to-end run here>`

## Correctness

- On all four 4-bit checkpoints the greedy output matches stock on 100.0% of tokens, and the maximum logit and cache differences are 0.0. That run went through the mlx-kda patcher, as noted above.
- The example directory has 345 pytest cases and they pass. 299 of them check the kernels for a bit-exact match with stock MLX.
- All five `mlx-kda verify` gates pass on unseen seeds: accuracy over several seeds and holdout shapes, strided and non-contiguous views, a NaN canary that guards against out-of-bounds writes, special values (zeros, huge values, -inf), and bitwise determinism.
- The special-values gate caught one bug before merge. The kernel returned NaN when `exp(A_log)` was inf and `softplus(...)` was 0. The fix is in this version.
- mlx-lm test suite on this branch: `<paste the result of python -m unittest discover tests/>`

## Fallbacks and what is unchanged

- The fused path runs only at inference (`not self.training`), with Metal available, the GPU as the default device, no per-sequence `lengths` on the cache, and `head_k_dim` and `head_v_dim` both multiples of 32. Every other case runs the existing code.
- The cache layout is unchanged: `cache[0]` holds the conv state and `cache[1]` holds the float32 recurrent state, and `cache.advance(S)` is called as before.
- The four input projections (`in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`) are not touched. An earlier draft fused them, which changed MLX's tiled `qmm` schedules at prefill and gave a 5.59 logit error and a 46.1% greedy match on 0.8B. That idea is not in this pull request.
- The MLP, the attention layers and the sharding code after `out_proj` are unchanged.

## Known limits

- Whole-model gains are small. Decode is 1.12x on 0.8B and 1.01x on 9B. The larger models are DRAM bound on the MLP and `lm_head` weights, which take 85 to 90% of token time, so a faster GDN block barely moves the total.
- Prefill tok/s is lower on 2B (0.95x) and 4B (0.89x) in the end-to-end run. I have not isolated the cause. The run was 3 rounds on battery, and one isolated prefill row in the profile (the 2B conv step, cold) is also slower than stock; the example README has that table. If this is a concern, one option is to take the fused path only at decode sizes.
- The end-to-end table is not a measurement of this branch, for the reason given under "Results".
- The isolated numbers use a 160 MiB cold ring, not 192 MiB.
- I measured one machine, an M4 Max on battery.
- This adds a module of generated MSL to maintain for a gain that mostly shows on the smallest checkpoint. I understand if that trade does not fit mlx-lm, and I am happy to keep it downstream.

## Reproduce

The kernels, the stock baselines, the FP32 references and both benchmarks are in [`examples/qwen35_fast_1_9b`](https://github.com/rachittshah/mlx-kda/tree/main/examples/qwen35_fast_1_9b).

```bash
git clone https://github.com/rachittshah/mlx-kda && cd mlx-kda
uv sync
uv run mlx-kda hardware
uv run pytest examples/qwen35_fast_1_9b
uv run mlx-kda verify examples/qwen35_fast_1_9b --json
uv run mlx-kda profile examples/qwen35_fast_1_9b --json
uv run python examples/qwen35_fast_1_9b/benchmark_e2e.py --rounds 3 --decode-tokens 128 \
  --csv qwen35_e2e.csv --samples qwen35_samples.json
```

`mlx-kda profile` produces the isolated warm and cold numbers. `benchmark_e2e.py` downloads the four 4-bit checkpoints (0.42 GB to 5.04 GB of weights each) and produces the end-to-end table. Add `--kernels-only` to leave the input projections alone, which is the closest match to this pull request.

Coding agents drafted these kernels in mlx-kda and a second agent audited the branch before merge. `candidates.jsonl` in the example directory logs every candidate, including the rejected ones.
