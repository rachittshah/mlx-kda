# Contributing

Thanks for helping make MLX faster on Apple Silicon. There are three useful ways to contribute, from least to most effort.

## 1. Ask for a kernel

Open a [wishlist issue](.github/ISSUE_TEMPLATE/wishlist.yml). Give the chip and GPU core count, the `mlx-lm` model and layer where the time goes, the shapes, and a baseline snippet that runs in a few seconds. A request with a reproducible baseline gets picked up much faster than one without.

If you prefer a pull request, add a folder `requests/<github-username>-<kernel-name>/` with a `README.md` and a `baseline.py`, and open the PR with the wishlist template (`?template=wishlist.md` on the compare URL). Merging the PR records the request.

## 2. Improve the skills or docs

The two skills under `skills/` are plain Markdown that agents read. Good changes are specific: a measured number for a chip we do not cover, an MSL pattern that compiles and is checked against a reference, a benchmark trap you hit in practice.

Every MSL snippet you add must run under `mx.fast.metal_kernel` on MLX 0.32.5 or later and match a pure MLX reference with `mx.allclose`. Say which chip you ran it on.

## 3. Land a kernel

Follow [docs/agent-flow.md](docs/agent-flow.md). Your pull request adds one folder under `examples/` with:

- `task.py` returning a `KernelTask`, `baseline.py` with the verbatim upstream code and a float32 reference, and `kernels.py` with the candidate and a non-Metal fallback;
- `docs/draft.md`, `docs/plan.md`, `candidates.jsonl` and `benchmark.csv`, including candidates that failed;
- `test_*.py` that checks the candidate against the reference, with strided inputs and a holdout shape;
- a `README.md` with warm and SLC-cold numbers, the chip and GPU core count, and the commands that reproduce them.

The PR description should paste the output of `uv run mlx-kda verify examples/<task>` and `uv run mlx-kda profile examples/<task>`.

## Development setup

```bash
git clone https://github.com/rachittshah/mlx-kda
cd mlx-kda
uv sync
uv run pytest
uv run python scripts/hygiene_check.py
```

Use `uv add` for new dependencies. Do not use bare `pip`.

## Before you open a pull request

- `uv run pytest` passes on your Mac.
- `uv run python scripts/hygiene_check.py` passes. It scans tracked files and commit messages for local paths, emails, API keys and AI attribution lines.
- Commit messages describe the change in your own words, with no `Co-Authored-By` lines for tools.
- Benchmarks ran one at a time, on AC power, with Low Power Mode off. Numbers in the README come from those runs.
- Docs avoid em dashes and filler. `rg '\x{2014}' skills prompts docs` prints nothing.

CI runs the hygiene check and tests on a `macos-15` Apple Silicon runner, and an import and CPU-fallback check on Ubuntu. GitHub's hosted Mac runners are virtual machines, so CI only checks correctness; speed claims come from your own hardware.

## Licensing

By contributing you agree your work is released under the MIT License in [LICENSE](LICENSE). If you copy code from `ml-explore/mlx` or `mlx-lm` (both MIT), keep the attribution and note it in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Do not copy code from repositories with incompatible licenses.
