# Exporting a kernel to the Hugging Face Hub

`mlx-kda export-hf` packages a verified kernel into a portable directory with a model card, a manifest, SHA-256 checksums, and a self-contained `kernel.py`. This page shows what `export-hf` writes, how to wrap it for the Hugging Face `kernels` loader, and how to test and upload it.

The details below were checked against `kernels` 0.19.1 and `huggingface_hub` 2.6.0 on macOS with MLX 0.32.5.

## Run `mlx-kda export-hf`

First make sure the task passes all five verification gates (`export-hf` refuses to package a failing task unless you override it in Python). Then export:

```bash
uv run mlx-kda export-hf examples/my_kernel dist/my_kernel --repo-id <user>/my-kernel --version 0.1.0
```

That writes both the top-level package files and the Hugging Face `kernels` variant directory:

```text
dist/my_kernel/
  CARD.md                       summary, verified gates table, workload table, usage snippet
  build.toml                    kernel name, backend = "metal", Apple GPU arch strings (e.g. applegpu_g16s)
  kernel.py                     standalone run() with mx.fast.metal_kernel + non-Metal fallback
  metadata.json                 task metadata, verify report, and SHA-256 digests of the top-level files
  build/
    mlx-metal/
      __init__.py               copy of kernel.py loaded by `kernels`
      metadata.json             `kernels` metadata with `python-depends`, `backend`, and base64 SHA-256 digest
```

`kernel.py` does not import `mlx_kda`. On Apple Silicon with Metal available, `run(*inputs)` calls the compiled `mx.fast.metal_kernel` object (cached at module load time). On Linux, CPU, or when `MLX_KDA_FORCE_NO_METAL=1` is set, it runs the embedded reference function instead.

Verify the checksums and run either loader directly:

```python
from pathlib import Path
from kernels import get_local_kernel
from mlx_kda.exporter import load_exported, verify_export
import mlx.core as mx

assert verify_export("dist/my_kernel")["ok"]
mod = load_exported("dist/my_kernel")
k = get_local_kernel(Path("dist/my_kernel"))
x = mx.random.normal((4096,))
assert mx.allclose(mod.run(x), k.run(x)).item()
```

If your task uses a multi-dispatch candidate that cannot be captured by `KernelTask.metadata["export"]`, copy your self-contained candidate into `kernel.py` and `build/mlx-metal/__init__.py` while keeping the `MLX_KDA_FORCE_NO_METAL` fallback, and refresh the `digest` inside `build/mlx-metal/metadata.json`.

## Packaging details for Hugging Face `kernels` (`build/mlx-metal/`)

`kernels` 0.19.1 picks a build variant from `build/`. For MLX it supports one noarch variant directory, `build/mlx-metal/` (versioned MLX variants are not supported in 0.19.1, and `kernels` chooses `mlx-metal` when `mlx` is installed and `mx.metal.is_available()` is true). On a Linux host with `mlx[cpu]`, `kernels` looks for a CPU variant rather than Metal.

The smallest `build/mlx-metal/metadata.json` that `kernels` 0.19.1 parses (without digest verification):

```json
{
  "id": "_my_kernel_3f9a1c",
  "name": "my-kernel",
  "version": 1,
  "license": "MIT",
  "python-depends": [],
  "backend": {"type": "metal"}
}
```

Field notes:

- `id` becomes the module name in `sys.modules`. Include a short hash of the source so two versions of the same kernel do not collide.
- `python-depends` is required even when empty; omitting it raises `missing field python-depends`.
- `backend.type` must be `"metal"` for `mlx-metal` (and `mlx-kda export-hf` also writes `"archs"`).
- `export-hf` adds a `"digest"` block computed from `__init__.py` (matching `kernels._rust.Digest.hash_variant(kernels._rust.DigestAlgorithm.SHA256, "dist/my_kernel/build/mlx-metal")`). Without `"digest"`, `kernels` logs a warning and still imports the module.

A minimal `build/mlx-metal/__init__.py` with a cached `metal_kernel` and a non-Metal fallback:

```python
import mlx.core as mx

_SOURCE = """
    uint i = thread_position_in_grid.x;
    if (i >= n) return;
    out[i] = metal::exp(inp[i]);
"""

_kernel = None


def _get_kernel():
    global _kernel
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(
            name="my_exp",
            input_names=["inp", "n"],
            output_names=["out"],
            source=_SOURCE,
        )
    return _kernel


def run(x: mx.array) -> mx.array:
    if not mx.metal.is_available():
        return mx.exp(x)
    n = x.size
    (out,) = _get_kernel()(
        inputs=[x, n],
        grid=(n, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return out
```

## Test the `kernels` package locally

```python
from pathlib import Path
import mlx.core as mx
from kernels import get_local_kernel

k = get_local_kernel(Path("dist/my_kernel"))
x = mx.random.normal((4096,))
assert mx.allclose(k.run(x), mx.exp(x)).item()
```

Check how `kernels` sees the package before uploading:

```bash
uv run kernels info dist/my_kernel
```

It should print `Variant: mlx-metal` and `Backends: metal`. Also run your task's `mlx-kda verify` checks against `k.run` to be sure nothing broke during packaging.

## Publish to the Hub

Copy `CARD.md` to `README.md` inside `dist/my_kernel` so the Hub displays the kernel card. Kernel repositories use `--repo-type kernel`, and versions live on branches named `v1`, `v2`, and so on. `get_kernel(repo_id, version=1)` reads the `v1` branch.

```bash
cp dist/my_kernel/CARD.md dist/my_kernel/README.md
hf auth login
hf repo create <user>/my-kernel --repo-type kernel
hf upload <user>/my-kernel dist/my_kernel . --repo-type kernel --revision v1
```

Load it from Python:

```python
from kernels import get_kernel

k = get_kernel("<user>/my-kernel", version=1, trust_remote_code=True)
```

`trust_remote_code=True` is required unless the publishing organization is marked as a trusted kernel publisher on the Hub. Keep `__init__.py` short and readable so callers can inspect it in a minute.

## Writing a good card

Keep `README.md` (`CARD.md`) factual:

- what the kernel computes and which `mlx-lm` function it replaces;
- the chip and GPU core count it was measured on, with warm and SLC-cold latency per workload beside the baseline;
- the verification result across all five gates and the tolerances used;
- supported dtypes and shapes, and what happens outside them;
- the MLX version tested.

Leave out numbers you did not measure and chips you did not test.
