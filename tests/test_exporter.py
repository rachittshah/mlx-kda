"""Tests for the Hugging Face kernels-style exporter."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from conftest import requires_metal

from mlx_kda.exporter import export_hf_kernel, load_exported, verify_export
from mlx_kda.verify import GateResult, VerifyReport, verify_task


@pytest.fixture(scope="module")
def good_scale():
    from conftest import HAS_METAL

    if not HAS_METAL:
        pytest.skip("Metal GPU is not available")
    from _tasks import make_scale_task

    task = make_scale_task("good")
    report = verify_task(task)
    assert report.passed, report.to_dict()
    return task, report


@requires_metal
def test_export_writes_package_and_hashes_verify(good_scale, tmp_path):
    task, report = good_scale
    out = tmp_path / "export"
    meta = export_hf_kernel(task, out, report=report, repo_id="example/toy-scale")

    for f in ("kernel.py", "metadata.json", "CARD.md", "build.toml",
              "build/mlx-metal/__init__.py", "build/mlx-metal/metadata.json"):
        assert (out / f).is_file(), f
    on_disk = json.loads((out / "metadata.json").read_text())
    assert on_disk["files"] == meta["files"]
    assert {"kernel.py", "CARD.md", "build.toml",
            "build/mlx-metal/__init__.py", "build/mlx-metal/metadata.json"} <= set(on_disk["files"])
    assert on_disk["backend"] == "metal"
    assert on_disk["verify"]["passed"] is True
    assert on_disk["has_metal_dispatch"] is True
    assert {w["name"] for w in on_disk["workloads"]} == {w.name for w in task.workloads}
    assert on_disk["gpu_archs"] and all(a.startswith("applegpu_") for a in on_disk["gpu_archs"])

    assert verify_export(out)["ok"] is True
    (out / "CARD.md").write_text((out / "CARD.md").read_text() + "\ntampered\n")
    check = verify_export(out)
    assert check["ok"] is False and check["mismatched"] == ["CARD.md"]

    # No absolute home paths leak into the exported files.
    home = str(Path.home())
    for f in out.rglob("*"):
        if f.is_file():
            assert home not in f.read_text(), f


@requires_metal
def test_kernels_get_local_kernel_loads_export(good_scale, tmp_path):
    kernels = pytest.importorskip("kernels")
    import mlx.core as mx
    import numpy as np

    task, report = good_scale
    out = tmp_path / "hf_local"
    export_hf_kernel(task, out, report=report)
    loaded = kernels.get_local_kernel(out)
    x = mx.random.normal((512,), key=mx.random.key(9))
    y = loaded.run(x)
    np.testing.assert_allclose(np.array(y), np.array(task.reference_fn(x)), atol=1e-5, rtol=1e-5)


@requires_metal
def test_card_and_build_toml_content(good_scale, tmp_path):
    task, report = good_scale
    out = tmp_path / "export"
    export_hf_kernel(task, out, report=report)
    card = (out / "CARD.md").read_text()
    assert task.upstream_source in card
    assert "| accuracy | pass |" in card and "| determinism | pass |" in card
    assert "from kernels import get_kernel" in card and "MIT" in card
    toml = (out / "build.toml").read_text()
    assert 'backend = "metal"' in toml
    try:
        import tomllib

        parsed = tomllib.loads(toml)
        assert parsed["general"]["name"] == task.name
    except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
        pass


@requires_metal
@pytest.mark.parametrize("shape", [(4096,), (33, 77), (1000,)])
def test_loaded_kernel_runs_metal_and_matches_reference(good_scale, tmp_path, shape):
    import mlx.core as mx
    import numpy as np

    task, report = good_scale
    out = tmp_path / "export"
    export_hf_kernel(task, out, report=report)
    mod = load_exported(out)
    assert mod.HAS_METAL is True
    assert mod.KERNEL_NAME == "mlxkda_toy_scale_good"
    x = mx.random.normal(shape, key=mx.random.key(3))
    y = mod.run(x)
    np.testing.assert_allclose(np.array(y), np.array(task.reference_fn(x)), atol=1e-5, rtol=1e-5)


@requires_metal
def test_softmax_export_uses_rows_grid(tmp_path):
    import mlx.core as mx
    import numpy as np

    from _tasks import make_softmax_task

    task = make_softmax_task("good")
    export_hf_kernel(task, tmp_path / "sm", report=verify_task(task, gates=["accuracy"]))
    mod = load_exported(tmp_path / "sm")
    x = mx.random.normal((37, 999), key=mx.random.key(1))
    np.testing.assert_allclose(np.array(mod.run(x)), np.array(task.reference_fn(x)), atol=1e-5, rtol=1e-4)


@requires_metal
def test_refuses_failing_or_missing_report(tmp_path):
    from _tasks import make_scale_task

    task = make_scale_task("overfit")
    failing = verify_task(task, gates=["accuracy"])
    assert not failing.passed
    with pytest.raises(ValueError, match="not passing"):
        export_hf_kernel(task, tmp_path / "a", report=failing)
    with pytest.raises(ValueError, match="no verify report"):
        export_hf_kernel(task, tmp_path / "b")
    with pytest.raises(ValueError):
        export_hf_kernel(task, tmp_path / "c", report=failing.to_dict())
    assert not (tmp_path / "a").exists()
    # Explicit override still works and records the failing report.
    meta = export_hf_kernel(task, tmp_path / "d", report=failing, require_passing=False)
    assert meta["verify"]["passed"] is False


def test_refuses_without_mlx_objects(tmp_path):
    from mlx_kda.contract import KernelTask

    task = KernelTask(
        name="t", title="t", category="c", upstream_source="s",
        reference_fn=lambda x: x, baseline_fn=lambda x: x, candidate_fn=lambda x: x,
        make_inputs=lambda p, s: (), workloads=[], estimate_bytes=lambda p: 0, estimate_flops=lambda p: 0,
    )
    bad = VerifyReport(task="t", passed=False, gates=[GateResult("accuracy", False)])
    with pytest.raises(ValueError):
        export_hf_kernel(task, tmp_path / "x", report=bad)


@requires_metal
def test_overwrite_guard(good_scale, tmp_path):
    task, report = good_scale
    out = tmp_path / "export"
    export_hf_kernel(task, out, report=report)
    with pytest.raises(FileExistsError):
        export_hf_kernel(task, out, report=report)
    export_hf_kernel(task, out, report=report, overwrite=True, version="0.2.0")
    assert json.loads((out / "metadata.json").read_text())["version"] == "0.2.0"


@requires_metal
def test_kernel_py_fallback_in_subprocess(good_scale, tmp_path):
    task, report = good_scale
    out = tmp_path / "export"
    export_hf_kernel(task, out, report=report)
    script = textwrap.dedent(
        """
        import importlib.util, json, sys
        import numpy as np
        spec = importlib.util.spec_from_file_location("exported_kernel", sys.argv[1])
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        x = np.linspace(-3, 3, 1001, dtype=np.float32)
        y = np.array(mod.run(x))
        print(json.dumps({"has_metal": mod.HAS_METAL, "name": mod.KERNEL_NAME,
                          "max_err": float(np.abs(y - (2 * x + 1)).max())}))
        """
    )
    env = dict(os.environ, MLX_KDA_FORCE_NO_METAL="1")
    proc = subprocess.run(
        [sys.executable, "-c", script, str(out / "kernel.py")],
        capture_output=True, text=True, env=env, cwd=tmp_path, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert res["has_metal"] is False
    assert res["name"] == "mlxkda_toy_scale_good"
    assert res["max_err"] < 1e-5


@requires_metal
def test_lambda_reference_exports_clear_fallback_error(good_scale, tmp_path):
    import dataclasses

    task, report = good_scale
    lam_task = dataclasses.replace(task, reference_fn=lambda x: x * 2 + 1)
    out = tmp_path / "lam"
    export_hf_kernel(lam_task, out, report=report)
    env = dict(os.environ, MLX_KDA_FORCE_NO_METAL="1")
    script = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('k', sys.argv[1])\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "try:\n    m.run([1.0])\nexcept NotImplementedError as e:\n    print('NIE', e)\n"
    )
    proc = subprocess.run([sys.executable, "-c", script, str(out / "kernel.py")],
                          capture_output=True, text=True, env=env, cwd=tmp_path, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.startswith("NIE") and "lambda" in proc.stdout
