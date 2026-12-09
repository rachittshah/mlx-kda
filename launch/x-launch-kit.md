# X launch kit for mlx-kda

Every number here was measured on one Apple M4 Max (32-core GPU, 36 GB), MLX 0.32.5, mlx-lm 0.32.2, on Dec 8 2026, on battery in low power mode. Each one traces to an `examples/*/README.md`, an `examples/*/benchmark.csv`, or [neon-audit-measurements.md](neon-audit-measurements.md). Copy the posts exactly. If you change a number, check it against those files first.

Two terms recur in the posts:

- Warm: the same inputs on every call, so small inputs stay in the 36 MB system-level cache (SLC).
- Cold: the calls rotate through a ring of distinct buffers of at least 192 MiB, more than 5x the SLC. The Qwen3.5 isolated kernel numbers used the profiler's 160 MiB ring.

## Lead post

Pick one variant. Each one stands alone, has no URL and no hashtag, and goes out with the same image: `assets/hero-agx-bench.svg`, exported to PNG at 1200x630 (command in the rollout playbook).

### Variant 1 (recommended)

```text
Kernel design agents (KDA) sped up Kimi Delta Attention (also KDA) on an M4 Max without Xcode. A second model audited every branch and caught tests hiding a bug.

DeepSeek-V4.1 sinkhorn: 31.26x DRAM-cold
Vector-gated DeltaNet: 2.9x warm
Qwen3.5-0.8B 4-bit: 290 tok/s, bit-exact
```

The sinkhorn figure is the measured 31.26x, written out in full so the post never rounds up. The 2.9x is the warm figure; cold is 2.08x and reply 1 gives both.

### Variant 2

```text
An 8 MiB input fits in the M4 Max's 36 MB SLC cache, so a sum kernel reads 273.3 GB/s warm and 128.9 GB/s cold (distinct buffers). That 2.12x comes from the cache alone.

Stock gated_delta is the reverse: slower warm than cold, from cache-bank contention.
```

The cold ring for the 8 MiB run was 168 MiB of distinct buffers. Reply 1 defines cold for the kernel numbers.

### Variant 3

```text
Claude Opus and Fable wrote these MLX Metal kernels. A Gemini 4 Neon agent audited every branch adversarially and found real bugs in 5 of 5 before merge.

One example: a float32 beta was silently cast to bf16, and the state error grew about 12,000x.
```

## Reply thread

Post these four as replies to the lead post, in order.

### Reply 1: kernels and numbers

```text
Speedup over the stock mlx-lm Metal kernels, warm / cold. Cold is a >= 192 MiB ring of distinct buffers.

DeepSeek-V4.1 sinkhorn: 31.23x / 31.26x
Vector-gated DeltaNet: 2.90x / 2.08x
Kimi-K3 attn_res_combine: 1.59x / 1.51x
Qwen3.5 fused GDN step: 4.05x / 3.74x (160 MiB ring)
```

### Reply 2: the five traps

```text
Five traps the audit caught before merge:

1. A "cold" ring that still fit in the 36 MB SLC
2. Stock gated_delta running slower warm than cold
3. A gate that passed NaN where the reference was -inf
4. Silent dtype casts
5. 4-bit prefill drift: 46.1% greedy match, now 100.0%
```

### Reply 3: how it works

```text
How it works: a profiler that reads the GPU through Metal and IOKit without Xcode, a 5-gate verifier (accuracy, strided views, out-of-bounds writes, special values, determinism), agent skills that teach the loop, export to the Hugging Face kernels format, and a Colab notebook.
```

### Reply 4: links

Replace `<PR1>` to `<PR4>` with the real pull request numbers before posting. A real number is no longer than its placeholder, so the post stays inside the limit.

```text
https://github.com/rachittshah/mlx-kda
Colab: https://colab.research.google.com/github/rachittshah/mlx-kda/blob/main/notebooks/mlx_kda_colab_demo.ipynb
Wishlist: https://github.com/rachittshah/mlx-kda/issues/new?template=wishlist.yml
ml-explore/mlx-lm#<PR1> #<PR2> #<PR3> #<PR4>
```

## Character counts

Measured with Python `len()` on the exact text inside each block above. X counts every URL as 23 characters, so reply 4 is shorter on X than its raw length.

| Post | Python `len()` | Limit | Length as X counts it |
|---|---:|---:|---:|
| Lead post, variant 1 | 277 | 280 | 277 |
| Lead post, variant 2 | 255 | 280 | 255 |
| Lead post, variant 3 | 249 | 280 | 249 |
| Reply 1 | 275 | 280 | 275 |
| Reply 2 | 274 | 280 | 274 |
| Reply 3 | 277 | 280 | 277 |
| Reply 4 | 278 | 280 | 133 |
| Show HN title | 67 | 80 | 67 |

The Show HN first comment is 243 words.

To re-check after an edit, run this from the repo root. It prints the length of each block in order:

```bash
python3 -c "import re,pathlib;[print(len(b)) for b in re.findall(r'\`\`\`text\n(.*?)\n\`\`\`', pathlib.Path('launch/x-launch-kit.md').read_text(), re.S)]"
```

## Rollout playbook

### Before you post

1. File the four upstream mlx-lm pull requests first, in the order given in `launch/upstream-mlx-lm-prs/README.md`. Paste their numbers into reply 4.
2. Confirm that `assets/hero-agx-bench.svg` and `notebooks/mlx_kda_colab_demo.ipynb` are on `main`. The Colab link in reply 4 returns a 404 until the notebook is there.
3. Check that the hero image shows the same digits as the post you picked. It is built by `scripts/build_figures.py`, so fix numbers there and rebuild instead of editing the SVG.
4. Export the image (next section) and attach it to the lead post only.

### Image export

The lead post needs a 1200x630 PNG. With librsvg (`brew install librsvg`):

```bash
rsvg-convert -w 1200 -h 630 assets/hero-agx-bench.svg -o hero-agx-bench.png
```

With a headless Chrome or Chromium, where `CHROME` is the path to your browser binary:

```bash
"$CHROME" --headless --hide-scrollbars --window-size=1200,630 \
  --screenshot=hero-agx-bench.png "file://$(pwd)/assets/hero-agx-bench.svg"
```

Open the PNG and read every number on it before you attach it.

### Posting window

Post Tuesday to Thursday between 8:30 and 10:00 PT. That is 22:00 to 23:30 IST while the US is on standard time. Post the lead, then the four replies within a couple of minutes, so the thread is complete when the first readers arrive.

### After you post

- Stay online for the first two hours and answer every technical question with a number and a file path.
- Reply to MLX maintainers and to people who publish Apple Silicon ML benchmarks when they post about kernel speed or about the models covered here. Lead with the trap that applies to their post (the warm and cold gap is the most common one), then link the repo. Use the handles you already follow; this kit does not list any.
- When someone asks for a kernel, send them the wishlist issue form from reply 4.
- When someone reports a number from another chip, ask for the output of `mlx-kda hardware` and add the result to the repo with their permission.
- If a maintainer disputes a number, re-run it, post the new output, and correct the thread if they are right.

### What not to claim

- Do not present these as whole-model speedups. End to end, Qwen3.5-9B-4bit decode moves from 33.2 to 33.4 tok/s, which is 1.01x. Larger models spend 85 to 90% of token time reading MLP and lm_head weights from DRAM.
- Do not call 290 tok/s a kernel number. It is end-to-end decode on Qwen3.5-0.8B-4bit (259.2 to 290.6 tok/s, 1.12x), with a 100.0% greedy match and 0.0 logit and cache difference against stock.
- Do not say prefill got faster on every Qwen3.5 size. Patched prefill is 0.95x on 2B and 0.89x on 4B.
- Do not attribute the Kimi-K3 decode gain (1.26x to 1.33x at N <= 16) to the shader. It comes from `mx.compile` tracing, and the dispatch floor bounds it.
- Do not quote 31.26x without the shape. It is DeepSeek-V4.1 sinkhorn prefill (`HC4_N16384_IT20`). Decode on the same kernel is 1.21x.
- Do not write 2.9x for the vector-gated DeltaNet kernel without the word warm. Cold is 2.08x, and one holdout shape (`holdout_dv100_odd`) runs 0.97x cold.
- Do not use "bit-exact" for the sinkhorn, DeltaNet or Kimi kernels. They match a float32 oracle within tolerance. Bit-exact applies to the patched Qwen3.5 checkpoints against stock.
- Do not generalize to other chips. Every number comes from one M4 Max with a 32-core GPU, on battery in low power mode.
- Do not say the upstream pull requests are merged or endorsed until they are.

## Show HN

### Title

```text
Show HN: mlx-kda, agents that write and audit Metal kernels for MLX
```

### First comment

```text
Author here. I wanted to see how far coding agents could get writing Metal kernels for MLX once I made it hard for them to fool me with a benchmark.

mlx-kda has a profiler, a verifier and two agent skills. The profiler reads the GPU through Metal and IOKit, so it works without the 30 GB Xcode install. It times every kernel warm (same inputs each call) and cold (a ring of distinct buffers of at least 192 MiB, because the M4 Max has a 36 MB system-level cache). The verifier runs five gates: accuracy against an FP32 oracle, strided views, an out-of-bounds canary, special values and bitwise determinism.

Claude Opus and Fable drafted the kernels. A Gemini 4 Neon agent audited every branch before merge and found real bugs in 5 of 5. One was a float32 beta silently cast to bf16, which raised the final state error about 12,000x.

Against the stock mlx-lm kernels on one M4 Max, on battery: DeepSeek-V4.1 sinkhorn is 31.26x faster cold, vector-gated DeltaNet is 2.90x warm and 2.08x cold, and Kimi-K3 attn_res_combine is 1.51x cold.

Whole-model gains are much smaller. Qwen3.5-0.8B decodes at 290.6 tok/s against 259.2 stock (1.12x), and the 9B model gains 1.01x because weight reads dominate. One holdout shape runs 0.97x cold. I measured a single chip, so numbers from other M-series machines would help.

Four patches for mlx-lm are in the repo. I would like to hear where the method is wrong.
```
