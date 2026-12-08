# Third-Party Notices

`mlx-kda` is licensed under the MIT License (see [LICENSE](LICENSE)).

## Baseline Kernel References (`ml-explore/mlx-lm` and `ml-explore/mlx`)

Baseline reference implementations benchmarked in `examples/` (`gated_delta`, `kimi_k3` attention residuals, and `deepseek_v41` Sinkhorn routing) are derived from [ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm), Copyright (c) 2023-2026 Apple Inc., distributed under the MIT License:

```text
MIT License

Copyright © 2023-2024 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Workflow Inspiration

The task-contract, candidate lineage (`candidates.jsonl`), and skill-driven profiling architecture is inspired by [NVlabs/kda](https://github.com/NVlabs/kda) (Apache-2.0 / CC-BY-4.0) and [mit-han-lab/ncu-report-skill](https://github.com/mit-han-lab/ncu-report-skill) (MIT). No code or restricted CuTe-DSL artifacts from those repositories are copied into `mlx-kda`.
