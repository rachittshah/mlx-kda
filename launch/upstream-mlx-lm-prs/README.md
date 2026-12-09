# Upstream mlx-lm pull requests

This folder holds four pull request descriptions for `ml-explore/mlx-lm`, one per kernel. Each description is ready to paste. File all four before the launch post, because reply 4 in `launch/x-launch-kit.md` links their numbers.

The patches live next to the examples in this repo. They were cut against mlx-lm `0.32.2` (`gated_delta`, `qwen3_5`) and `main` at `3c5fda5` (`deepseek_v41`, `kimi_k3`), and apply with `patch -p1 --fuzz=0`.

## The four pull requests

Speedups are warm / cold against the stock mlx-lm Metal kernel on an Apple M4 Max (32-core GPU, 36 GB, MLX 0.32.5, mlx-lm 0.32.2, battery power). Warm reuses the same inputs on every call. Cold rotates through a ring of distinct buffers of at least 192 MiB, except row 4, which used the profiler's 160 MiB ring.

| Order | Description | mlx-lm file | Patch | Patch lines | Headline, warm / cold |
|---|---|---|---|---:|---|
| 1 | `01-deepseek-v41-sinkhorn.md` | `mlx_lm/models/deepseek_v41/kernels.py` | `examples/deepseek_v41_sinkhorn/upstream_mlx_lm.patch` | 390 | 31.23x / 31.26x on `HC4_N16384_IT20` prefill |
| 2 | `02-gated-delta-vector-kernel.md` | `mlx_lm/models/gated_delta.py` | `examples/gated_delta_kda/upstream_mlx_lm.patch` | 270 | 2.90x / 2.08x on `prefill_t256` |
| 3 | `03-kimi-k3-attn-res-combine.md` | `mlx_lm/models/kimi_k3/kernels.py` | `examples/kimi_k3_attn_res/upstream_mlx_lm.patch` | 413 | 1.59x / 1.51x on `K16_N128_D7168` |
| 4 | `04-qwen3-5-fused-gdn.md` | `mlx_lm/models/qwen3_5.py`, plus one new module | `examples/qwen35_fast_1_9b/upstream_mlx_lm.patch` | 164 | 4.05x / 3.74x on the isolated 4B/9B prefill kernel |

## Order to file

File the one with the smallest risk first.

1. Sinkhorn. It changes one function in one file and keeps the signature. It is faster on all 38 measured rows and its error against the FP32 oracle is 2.98e-07.
2. Gated delta. It adds one branch after the existing packed-kernel check and leaves the current kernels in place. One holdout shape runs 0.97x cold, and the description says so.
3. Kimi-K3. It rewrites the kernel and wraps decode calls in `mx.compile`, which changes how the call is dispatched. The gain is smaller (1.51x cold on the main prefill shape).
4. Qwen3.5. It changes the model's forward path and needs a new module. Whole-model gains are small (1.01x decode on 9B) and prefill tok/s drops on 2B and 4B, so expect the most questions here.

If a maintainer asks for a style change on the first pull request, make the same change in the others before you file them.

## How to apply a patch

Clone both repos side by side, make a branch, dry-run the patch, then apply it.

```bash
git clone https://github.com/ml-explore/mlx-lm
git clone https://github.com/rachittshah/mlx-kda
cd mlx-lm
git checkout -b sinkhorn-register-kernel
patch -p1 --fuzz=0 --dry-run < ../mlx-kda/examples/deepseek_v41_sinkhorn/upstream_mlx_lm.patch
patch -p1 --fuzz=0 < ../mlx-kda/examples/deepseek_v41_sinkhorn/upstream_mlx_lm.patch
```

Use one branch per pull request, each started from `main`:

| Order | Suggested branch | Patch path from the mlx-lm checkout |
|---|---|---|
| 1 | `sinkhorn-register-kernel` | `../mlx-kda/examples/deepseek_v41_sinkhorn/upstream_mlx_lm.patch` |
| 2 | `gated-delta-vector-kernel` | `../mlx-kda/examples/gated_delta_kda/upstream_mlx_lm.patch` |
| 3 | `kimi-k3-attn-res-single-pass` | `../mlx-kda/examples/kimi_k3_attn_res/upstream_mlx_lm.patch` |
| 4 | `qwen35-fused-gdn` | `../mlx-kda/examples/qwen35_fast_1_9b/upstream_mlx_lm.patch` |

If the dry run fails, `main` has moved since those baselines. Rebase the patch by hand and re-run the tests. Do not raise the fuzz value to force it through.

### Extra step for the Qwen3.5 patch

The Qwen3.5 patch imports `fused_conv1d_silu_qknorm_split` and `fused_rmsnorm_silu_gate_split` from `mlx_lm/models/qwen35_fast_kernels.py`, and it does not create that file. Both functions are defined in `examples/qwen35_fast_1_9b/kernels.py`, so copy that file in before you apply the patch:

```bash
git checkout main && git checkout -b qwen35-fused-gdn
cp ../mlx-kda/examples/qwen35_fast_1_9b/kernels.py mlx_lm/models/qwen35_fast_kernels.py
patch -p1 --fuzz=0 < ../mlx-kda/examples/qwen35_fast_1_9b/upstream_mlx_lm.patch
python -c "import mlx_lm.models.qwen3_5"
```

Then tidy the new module before you file:

- It imports `mlx_lm.models.activations` and `mlx_lm.models.gated_delta` by absolute path. Switch to relative imports to match the neighboring files.
- It also carries the stock baselines and FP32 references that the mlx-kda tests use (`stock_conv1d_silu_qknorm`, `reference_conv1d_silu_qknorm_fp32` and the two gate equivalents). Move them into the mlx-lm tests or drop them.

## Tests to run in mlx-lm before filing

Read mlx-lm's `CONTRIBUTING.md` first and follow it where it differs from this list. These are the commands I expect it to ask for:

```bash
uv pip install -e .
pre-commit run --files <files you changed>
python -m unittest discover tests/
```

Then run one generation on the GPU with a checkpoint that reaches the changed kernel, once on `main` and once on the branch:

```bash
mlx_lm.generate --model <checkpoint that uses this kernel> --prompt "Explain what a cache is in one sentence." --max-tokens 64
```

For the Qwen3.5 pull request use `mlx-community/Qwen3.5-0.8B-4bit`. Its greedy output on the branch must match `main` token for token.

The pull request should carry its own tests. Port the cases that matter from the example's test file (`examples/<dir>/test_*.py`) into mlx-lm's tests: the FP32 reference comparison, a strided input, a holdout shape and the special values.

Last, confirm the source kernel still passes in this repo on the machine you file from:

```bash
cd ../mlx-kda
uv sync
uv run pytest examples/<dir>
uv run mlx-kda verify examples/<dir> --json
```

These two commands test the copy of the kernel in mlx-kda. They do not test the patched mlx-lm tree, which is why the ported tests matter.

## Pre-filing checklist

- [ ] `patch -p1 --fuzz=0 --dry-run` is clean against current `main`.
- [ ] The diff touches only the files named in the table above, one kernel per pull request.
- [ ] mlx-lm's formatting hooks and test suite pass on the branch.
- [ ] A generation smoke test runs on the GPU for a model that uses the kernel. For Qwen3.5, greedy output matches `main`.
- [ ] The pull request adds tests ported from the example directory.
- [ ] `uv run pytest examples/<dir>` and `uv run mlx-kda verify examples/<dir> --json` pass in mlx-kda.
- [ ] Every number in the description matches the example README, its `benchmark.csv`, or `launch/neon-audit-measurements.md`. Each one says warm or cold, and the cold ring size is stated.
- [ ] The hardware line is present and says battery power. This repo's `CONTRIBUTING.md` asks for AC power, so consider re-measuring on AC first. If you do, replace every number in the description and do not mix battery rows with AC rows.
- [ ] The "Known limits" section is intact. Do not trim the 0.97x row, the `mx.compile` attribution or the Qwen3.5 prefill drops to make the description shorter.
- [ ] For Qwen3.5, re-run the end-to-end benchmark on the pull request branch (or with `benchmark_e2e.py --kernels-only`) and paste those numbers. The table in the description was measured through `patch_qwen35_model`, which does more than the patch.
- [ ] Commit messages are in your own words. The description already says that coding agents drafted the kernel; keep that sentence.
- [ ] After filing, replace `<PR1>` to `<PR4>` in reply 4 of `launch/x-launch-kit.md` with the four pull request numbers.
