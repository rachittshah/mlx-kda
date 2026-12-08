"""Tests for mlx_kda.gputrace."""

from __future__ import annotations

import datetime as dt
import json
import os
import plistlib
import shutil
import struct
import sys
import zlib
from pathlib import Path

# The shared .venv's editable install points at the main checkout; make sure the
# package under test is the one in this tree.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
for _mod in [m for m in sys.modules if m == "mlx_kda" or m.startswith("mlx_kda.")]:
    if not str(getattr(sys.modules[_mod], "__file__", "") or "").startswith(str(_SRC)):
        del sys.modules[_mod]

import pytest  # noqa: E402
from conftest import requires_metal  # noqa: E402

from mlx_kda import gputrace  # noqa: E402

KERNEL_SRC = b"#include <metal_stdlib>\nusing namespace metal;\nkernel void add_one(device float* x [[buffer(0)]]) { x[0] += 1; }\n"


def _name_tag(name: str) -> bytes:
    raw = name.encode() + b"\0"
    return b"NAME" + struct.pack("<H", len(raw)) + raw


def _fake_metallib(names: list[str]) -> bytes:
    body = b"".join(_name_tag(n) + b"TYPE\x01\x00\x02HASH" + b"\x00" * 32 + b"ENDT" for n in names)
    header = gputrace.MTLB_MAGIC + b"\x01\x80\x02\x00\x07\x00\x82\x01\x0e\x00\x00\x00"
    assert len(header) == 16
    total = len(header) + 8 + len(body)
    return header + struct.pack("<Q", total) + body


def _make_bundle(root: Path) -> Path:
    bundle = root / "synthetic.gputrace"
    bundle.mkdir()
    meta = {
        "(uuid)": "6F1C2A3B-0000-4000-8000-000000000001",
        "DYCaptureEngine.captured_frames_count": 1,
        "captured_at": dt.datetime(2026, 12, 8, 12, 0, 0),
        "device": {"name": "Apple M4 Max", "registryID": 4294969377},
        "blob": b"\x00\x01\xfe\xff",
    }
    with open(bundle / "metadata", "wb") as fh:
        plistlib.dump(meta, fh, fmt=plistlib.FMT_BINARY)
    (bundle / "capture").write_bytes(gputrace.MTSP_MAGIC + b"\x00" * 60)
    (bundle / "unsorted-capture").write_bytes(gputrace.MTSP_MAGIC + b"\x01" * 12)
    lib = _fake_metallib(["add_one", "custom_kernel_axpy_float"])
    (bundle / "MTLLibrary-0x1").write_bytes(b"\x00" * 7 + lib + b"\xff" * 5 + KERNEL_SRC + b"\x00")
    # Real captures keep MTSP streams as zlib chunks inside store0.
    store = (
        zlib.compress(b"\x00" * 100)
        + b"\x80\xb7\x01\x40\x00\x00\x01"
        + zlib.compress(gputrace.MTSP_MAGIC + b"\x00\x04" + b"\x01" * 70)
        + zlib.compress(b"padding " + KERNEL_SRC.replace(b"add_one", b"stored_kernel"))
    )
    (bundle / "store0").write_bytes(store)
    (bundle / "sub").mkdir()
    (bundle / "sub" / "empty").write_bytes(b"")
    return bundle


def store_mtsp_offset(bundle: Path) -> int:
    return len(zlib.compress(b"\x00" * 100)) + 7


def test_inspect_synthetic_bundle(tmp_path):
    bundle = _make_bundle(tmp_path)
    r = gputrace.inspect_gputrace(bundle)
    assert r["ok"] is True, r
    json.dumps(r)  # whole result is JSON-safe
    assert r["metadata"]["device"]["name"] == "Apple M4 Max"
    assert r["metadata"]["blob"] == "0001feff"
    assert r["metadata"]["captured_at"].startswith("2026-12-08")
    paths = {f["path"]: f["size"] for f in r["files"]}
    assert set(paths) == {"metadata", "capture", "unsorted-capture", "MTLLibrary-0x1", "store0", "sub/empty"}
    assert paths["capture"] == 64
    mtsp = {m["path"]: m for m in r["mtsp_files"]}
    assert set(mtsp) == {"capture", "unsorted-capture", f"store0@{store_mtsp_offset(bundle)}"}
    assert mtsp[f"store0@{store_mtsp_offset(bundle)}"]["size"] == 76
    assert r["zlib_chunks"] == 3
    assert any("kernel void stored_kernel" in s for s in r["msl_sources"])
    assert len(r["metal_libraries"]) == 1
    libinfo = r["metal_libraries"][0]
    assert libinfo["offset"] == 7
    assert libinfo["function_names"] == ["add_one", "custom_kernel_axpy_float"]
    assert r["function_names"] == ["add_one", "custom_kernel_axpy_float"]
    assert "custom_kernel_axpy_float" in r["symbols"]
    assert any("kernel void add_one" in s for s in r["msl_sources"])
    assert r["total_bytes"] == sum(paths.values())


@pytest.mark.parametrize(
    "setup",
    ["missing", "file", "no_metadata", "bad_plist", "truncated_mtlb"],
)
def test_inspect_malformed_bundles(tmp_path, setup):
    bundle = tmp_path / "bad.gputrace"
    if setup == "file":
        bundle.write_bytes(b"not a bundle")
    elif setup == "no_metadata":
        bundle.mkdir()
        (bundle / "capture").write_bytes(gputrace.MTSP_MAGIC)
    elif setup == "bad_plist":
        bundle.mkdir()
        (bundle / "metadata").write_bytes(b"bplist00\x00\x01garbage")
    elif setup == "truncated_mtlb":
        bundle.mkdir()
        with open(bundle / "metadata", "wb") as fh:
            plistlib.dump({"k": 1}, fh, fmt=plistlib.FMT_BINARY)
        (bundle / "lib").write_bytes(gputrace.MTLB_MAGIC + b"\xff" * 30 + b"NAME\xff\xffxx")
    r = gputrace.inspect_gputrace(bundle)
    if setup == "truncated_mtlb":
        # Readable metadata, garbage library header: still parses, no library reported.
        assert r["ok"] is True
        assert r["metal_libraries"] == []
    else:
        assert r["ok"] is False
        assert r["error"]


def test_mlx_capture_requires_env(monkeypatch, tmp_path):
    monkeypatch.delenv("MTL_CAPTURE_ENABLED", raising=False)
    r = gputrace.mlx_capture(tmp_path / "x.gputrace", lambda: 42)
    assert r["ok"] is False
    assert "MTL_CAPTURE_ENABLED" in r["error"]
    assert r["result"] == 42


def test_capture_gputrace_reports_failing_command(tmp_path):
    r = gputrace.capture_gputrace([sys.executable, "-c", "import sys; sys.exit(3)"], tmp_path / "t.gputrace")
    assert r["ok"] is False
    assert r["returncode"] == 3
    r = gputrace.capture_gputrace(["/nonexistent/binary"], tmp_path / "t.gputrace")
    assert r["ok"] is False and "failed to start" in r["error"]


CHILD = """
import os, sys
import mlx.core as mx
from mlx_kda.gputrace import mlx_capture

def work():
    a = mx.arange(4096, dtype=mx.float32)
    b = mx.exp(a * 0.001) + 1.0
    mx.eval(b)
    return float(b.sum().item())

r = mlx_capture(os.environ["MLX_KDA_GPUTRACE_PATH"], work)
print("CAPTURE_STATUS", r["ok"], r["error"])
sys.exit(0 if r["ok"] else 2)
"""


@requires_metal
def test_real_capture_in_subprocess(tmp_path):
    out = tmp_path / "real.gputrace"
    env = {"PYTHONPATH": os.pathsep.join([str(_SRC), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)}
    try:
        r = gputrace.capture_gputrace([sys.executable, "-c", CHILD], out, env=env, timeout=300)
        if r["returncode"] == 2 or not r.get("exists"):
            pytest.skip(f"Metal capture not available here: {r.get('stdout')} {r.get('stderr')}")
        assert r["ok"] is True, r
        info = r["inspect"]
        assert info["files"]
        assert isinstance(info["metadata"], dict) and info["metadata"]
        # MLX's own metallib is serialized into the capture; its kernels are named.
        assert info["metal_libraries"] and info["function_names"]
        assert info["mtsp_files"] and info["zlib_chunks"] > 0
        json.dumps(info)
    finally:
        shutil.rmtree(out, ignore_errors=True)  # real captures are ~150 MB
