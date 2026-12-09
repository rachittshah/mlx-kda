"""Checks for notebooks/mlx_kda_colab_demo.ipynb: format, text hygiene, and a full run.

The notebook is executed cell by cell with `exec()` in one shared namespace, so
these tests need neither nbclient nor ipykernel. One run uses the native backend;
the other fakes a Linux/Colab host (no Metal) to prove the fallback path works.
"""

from __future__ import annotations

import os
import platform
import re
import sys
import traceback
from pathlib import Path

import pytest

from conftest import HAS_METAL, requires_mlx

nbformat = pytest.importorskip("nbformat")

REPO_ROOT = Path(__file__).resolve().parents[1]
NB_DIR = REPO_ROOT / "notebooks"
NB_PATH = NB_DIR / "mlx_kda_colab_demo.ipynb"

SECTION_HEADINGS = (
    "## 1. Setup and the 2026 MLX backend split",
    "## 2. Hardware and roofline detection",
    "## 3. Live five-gate anti-reward-hacking verifier",
    "## 4. The four frontier tasks and the recorded M4 Max traces",
)
TASK_NAMES = ("deepseek_v41_sinkhorn", "kimi_k3_attn_res", "gated_delta_kda", "qwen35_fast_1_9b")
EXAMPLE_PACKAGES = TASK_NAMES

EM_DASH = "\u2014"
EN_DASH = "\u2013"
CURLY_QUOTES = ("\u2018", "\u2019", "\u201c", "\u201d")
# Split so this file itself never contains a literal home-directory path.
USER_PATH_RE = re.compile("/" + "Users" + r"/(?!you\b|username\b|runner\b)[A-Za-z0-9._-]+")
HOME_PATH_RE = re.compile("/" + "home" + r"/[a-z]")


def _read_nb():
    return nbformat.read(str(NB_PATH), as_version=4)


def _output_texts(cell) -> list[str]:
    texts: list[str] = []
    for out in cell.get("outputs", []):
        if out.get("output_type") == "stream":
            texts.append(str(out.get("text", "")))
        elif out.get("output_type") == "error":
            texts.extend(str(t) for t in out.get("traceback", []))
            texts.append(str(out.get("evalue", "")))
        data = out.get("data", {})
        if "text/plain" in data:
            plain = data["text/plain"]
            texts.append("".join(plain) if isinstance(plain, list) else str(plain))
    return texts


def _all_text(nb) -> str:
    parts: list[str] = []
    for cell in nb.cells:
        parts.append(cell.source)
        parts.extend(_output_texts(cell))
    return "\n".join(parts)


def test_notebook_is_valid_nbformat_v4():
    nb = _read_nb()
    nbformat.validate(nb)
    assert nb.nbformat == 4
    markdown = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    for heading in SECTION_HEADINGS:
        assert heading in markdown, f"missing section heading: {heading}"


def test_no_em_dashes_or_user_paths():
    nb = _read_nb()
    for idx, cell in enumerate(nb.cells):
        for text in [cell.source, *_output_texts(cell)]:
            assert EM_DASH not in text, f"cell {idx} contains an em dash"
            assert EN_DASH not in text, f"cell {idx} contains an en dash"
            for q in CURLY_QUOTES:
                assert q not in text, f"cell {idx} contains a curly quote"
            assert not USER_PATH_RE.search(text), f"cell {idx} contains a user home path"
            assert not HOME_PATH_RE.search(text), f"cell {idx} contains a Linux home path"


def test_required_facts_present():
    text = _all_text(_read_nb())
    required = (
        "0.32.5", "0.32.2", "mlx[cuda12]", "mlx[cpu]", "detect_hardware", "verify_task",
        *TASK_NAMES, "Kimi-K3", "DeepSeek-V4.1", "Qwen3.5", "kev-9b", "31.26x",
    )
    missing = [s for s in required if s not in text]
    assert not missing, f"notebook is missing: {missing}"


def test_code_cells_are_pure_python():
    for idx, cell in enumerate(_read_nb().cells):
        if cell.cell_type != "code":
            continue
        for out in cell.get("outputs", []):
            # Recorded outputs are plain printed text: no tracebacks, no rich blobs.
            assert out.get("output_type") == "stream", f"cell {idx} has a {out.get('output_type')} output"
        for line in cell.source.splitlines():
            assert not line.lstrip().startswith(("!", "%")), f"cell {idx} uses a shell or magic line"
        assert "display(" not in cell.source, f"cell {idx} uses display(); use print()"


def _is_magic_cell(source: str) -> bool:
    return any(line.lstrip().startswith(("!", "%")) for line in source.splitlines())


def _run_notebook(nb, cwd: Path, monkeypatch) -> dict:
    """exec() every pure-Python code cell in one namespace, from `cwd`, with installs disabled."""
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("MLX_KDA_NB_SKIP_INSTALL", "1")
    ns: dict = {"__name__": "__main__"}
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code" or _is_magic_cell(cell.source):
            continue
        try:
            exec(compile(cell.source, f"<notebook cell {idx}>", "exec"), ns)
        except Exception as exc:  # noqa: BLE001 - re-raise with the cell index
            raise AssertionError(
                f"notebook cell {idx} raised {type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            ) from exc
    return ns


def _is_example_module(name: str) -> bool:
    return name.startswith("mlx_kda_task_") or name.split(".")[0] in EXAMPLE_PACKAGES


@pytest.fixture
def isolated_mlx_state():
    """Restore the default device, sys.path and example modules after a notebook run.

    Example modules freeze Metal availability at import time, so they are purged
    before the run (forcing a fresh import under the current patches) and the
    originals are put back afterwards.
    """
    import mlx.core as mx

    device = mx.default_device()
    saved_path = list(sys.path)
    saved_modules = {k: v for k, v in sys.modules.items() if _is_example_module(k)}
    for name in saved_modules:
        del sys.modules[name]
    try:
        yield mx
    finally:
        mx.set_default_device(device)
        sys.path[:] = saved_path
        for name in [k for k in sys.modules if _is_example_module(k)]:
            del sys.modules[name]
        sys.modules.update(saved_modules)


@requires_mlx
def test_notebook_executes_native(isolated_mlx_state, monkeypatch):
    from mlx_kda.lock import gpu_benchmark_lock

    with gpu_benchmark_lock():
        ns = _run_notebook(_read_nb(), NB_DIR, monkeypatch)
    assert ns["USE_METAL"] == HAS_METAL
    assert ns["demo_reports"]["good"].passed
    assert set(ns["frontier_reports"]) == set(TASK_NAMES)


@requires_mlx
def test_notebook_executes_linux_colab_fallback(isolated_mlx_state, monkeypatch):
    mx = isolated_mlx_state
    import mlx_kda.native
    from mlx_kda.lock import gpu_benchmark_lock

    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    monkeypatch.setattr(mlx_kda.native, "_is_apple_silicon", lambda: False)
    monkeypatch.setenv("COLAB_RELEASE_TAG", "ci-fallback")
    assert mx.metal.is_available() is False  # the nanobind submodule accepted the patch

    with gpu_benchmark_lock():
        ns = _run_notebook(_read_nb(), NB_DIR, monkeypatch)

    assert ns["IN_COLAB"] is True
    assert ns["USE_METAL"] is False
    hw = ns["hw"]
    assert hw.backend in {"mlx-cpu", "mlx-cuda"}
    assert hw.spec is None
    assert mlx_kda.native.load_native() is None
    assert ns["demo_reports"]["good"].passed
    assert set(ns["frontier_reports"]) == set(TASK_NAMES)
    assert os.environ.get("MLX_KDA_NB_SKIP_INSTALL") == "1"
