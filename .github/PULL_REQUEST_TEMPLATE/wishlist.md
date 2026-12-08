<!--
Wishlist pull request for an Apple Silicon kernel.
Open this template with: https://github.com/rachittshah/mlx-kda/compare/main...YOUR_BRANCH?template=wishlist.md

Add one folder: requests/<github-username>-<kernel-name>/
It must hold a README.md (copy the sections below) and a baseline.py that runs in a few seconds.
Merging this PR records the request. Agent logs, candidates and benchmark results get linked back here.
-->

## Request

Kernel: <!-- e.g. _attn_res_combine in mlx_lm/models/kimi_k3.py -->
Folder: `requests/<github-username>-<kernel-name>/`

## Hardware

| Field | Value |
| --- | --- |
| Chip | <!-- e.g. M4 Max --> |
| GPU cores | <!-- e.g. 32 --> |
| Unified memory | <!-- e.g. 36 GB --> |
| `mx.device_info()["architecture"]` | <!-- e.g. applegpu_g16s --> |
| macOS / MLX / mlx-lm | <!-- e.g. 15.6 / 0.32.5 / 0.32.2 --> |

Paste `mlx-kda hardware --json` here if you have it:

```json
```

## Where it hurts in mlx-lm

<!-- Model, layer, prefill or decode, and the evidence that this kernel is the bottleneck. -->

## Workloads

<!-- One row per shape. Include at least one holdout shape that is not a power of two. -->

| Name | Shape and dtype | Phase | Holdout |
| --- | --- | --- | --- |
| decode | | decode | no |
| prefill | | prefill | no |
| odd | | either | yes |

## Baseline

- [ ] `requests/<github-username>-<kernel-name>/baseline.py` builds random inputs, calls the current implementation and calls `mx.eval`.
- [ ] It runs on a clean `uv sync` install in under 10 seconds.
- [ ] It includes a pure MLX float32 reference, or the README links to the math.

Current timing (say warm or cold, and how you measured it):

```text
```

## Correctness bar

<!-- atol / rtol you accept, special values the kernel must handle (-inf masks, zeros, large inputs), and whether strided inputs occur in the real model. -->

## Checklist

- [ ] No private weights, client code, credentials or local machine paths in the folder.
- [ ] `uv run python scripts/hygiene_check.py` passes.
- [ ] Commit messages carry no AI attribution lines.
