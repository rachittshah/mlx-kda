"""Capture and inspect Metal `.gputrace` bundles without Xcode.

A `.gputrace` is a directory bundle: a binary-plist `metadata` file, an
`index`, `store*` files made of concatenated zlib chunks (the `MTSP` command
streams live inside those chunks), and serialized resources, which can include
whole Metal libraries (`MTLB` magic). `inspect_gputrace` pulls out
what is readable with the standard library; it never raises on bad input.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import os
import plistlib
import re
import struct
import subprocess
import zlib
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

MTLB_MAGIC = b"MTLB"
MTSP_MAGIC = b"MTSP"

_MAX_SCAN_BYTES = 256 * 1024 * 1024  # skip scanning content of larger files
_MAX_SYMBOLS = 2000
_MAX_SOURCES = 50
_IDENT_RE = re.compile(rb"[A-Za-z_][A-Za-z0-9_]{3,127}")
_NAME_TAG_RE = re.compile(rb"NAME(..)", re.DOTALL)
_KERNEL_MARKERS = (b"kernel void", b"[[kernel]]")
_ZLIB_HEADER_RE = re.compile(rb"\x78[\x01\x5e\x9c\xda]")
_MAX_CHUNKS = 20000
_MAX_INFLATED_BYTES = 512 * 1024 * 1024
_PRINTABLE = set(range(0x20, 0x7F)) | {0x09, 0x0A, 0x0D}


def _json_safe(value: Any, depth: int = 0) -> Any:
    if depth > 16:
        return repr(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (bytes, bytearray)):
        b = bytes(value)
        return b[:256].hex() + ("..." if len(b) > 256 else "")
    if isinstance(value, (_dt.datetime, _dt.date)):
        return value.isoformat()
    if isinstance(value, plistlib.UID):
        return int(value.data)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v, depth + 1) for v in value]
    return repr(value)


def _metallib_extent(data: bytes, offset: int) -> int | None:
    """Return the declared byte length of a metallib at `offset`, or None if the header doesn't fit."""
    remaining = len(data) - offset
    if remaining < 24:
        return None
    (declared,) = struct.unpack_from("<Q", data, offset + 16)
    return declared if 24 <= declared <= remaining else None


def _function_names(blob: bytes) -> list[str]:
    """Parse metallib function-list `NAME` tags: 'NAME' + u16 length + NUL-terminated name."""
    names: list[str] = []
    for m in _NAME_TAG_RE.finditer(blob):
        (length,) = struct.unpack("<H", m.group(1))
        start = m.end()
        raw = blob[start : start + length]
        if not raw.endswith(b"\0") or length < 2:
            continue
        try:
            name = raw[:-1].decode("ascii")
        except UnicodeDecodeError:
            continue
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) and name not in names:
            names.append(name)
    return names


def _printable_span(data: bytes, pos: int) -> tuple[int, int]:
    start = pos
    while start > 0 and data[start - 1] in _PRINTABLE:
        start -= 1
    end = pos
    while end < len(data) and data[end] in _PRINTABLE:
        end += 1
    return start, end


def _msl_sources(data: bytes, seen: set[str]) -> list[str]:
    """Return printable text regions that contain a kernel declaration."""
    found: list[str] = []
    for marker in _KERNEL_MARKERS:
        pos = data.find(marker)
        while pos != -1 and len(seen) < _MAX_SOURCES:
            start, end = _printable_span(data, pos)
            region = data[start:end].decode("ascii", errors="replace").strip()
            if region and region not in seen:
                seen.add(region)
                found.append(region)
            pos = data.find(marker, end)
    return found


def _zlib_chunks(data: bytes) -> Iterator[tuple[int, bytes]]:
    """Yield `(offset, inflated)` for each complete zlib stream embedded in `data`."""
    view = memoryview(data)
    window = 64 * 1024
    pos = 0
    count = 0
    inflated_total = 0
    while count < _MAX_CHUNKS and inflated_total < _MAX_INFLATED_BYTES:
        m = _ZLIB_HEADER_RE.search(data, pos)
        if m is None:
            return
        start = m.start()
        obj = zlib.decompressobj()
        parts: list[bytes] = []
        fed = start
        size = 0
        try:
            # Feed bounded windows so a candidate never copies the whole file tail.
            while not obj.eof and fed < len(data) and inflated_total + size < _MAX_INFLATED_BYTES:
                piece = obj.decompress(view[fed : fed + window])
                fed = min(fed + window, len(data))
                parts.append(piece)
                size += len(piece)
        except zlib.error:
            pos = start + 1
            continue
        if not obj.eof:
            pos = start + 1
            continue
        end = fed - len(obj.unused_data)
        yield start, b"".join(parts)
        count += 1
        inflated_total += size
        pos = max(end, start + 2)


def inspect_gputrace(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Summarize a `.gputrace` bundle. Returns `{"ok": False, "error": ...}` on malformed input."""
    try:
        root = Path(path)
        if not root.exists():
            return {"ok": False, "error": f"path does not exist: {root}"}
        if not root.is_dir():
            return {"ok": False, "error": f".gputrace must be a directory bundle: {root}"}
        meta_path = root / "metadata"
        if not meta_path.is_file():
            return {"ok": False, "error": "bundle has no metadata file"}
        try:
            with open(meta_path, "rb") as fh:
                metadata = plistlib.load(fh)
        except Exception as exc:
            return {"ok": False, "error": f"metadata is not a valid plist: {type(exc).__name__}: {exc}"}

        files: list[dict[str, Any]] = []
        mtsp: list[dict[str, Any]] = []
        libraries: list[dict[str, Any]] = []
        function_names: list[str] = []
        symbols: list[str] = []
        sources: list[str] = []
        seen_src: set[str] = set()
        seen_sym: set[str] = set()
        n_chunks = 0

        for dirpath, _dirnames, filenames in os.walk(root):
            for fname in sorted(filenames):
                fpath = Path(dirpath) / fname
                rel = str(fpath.relative_to(root))
                try:
                    size = fpath.stat().st_size
                except OSError:
                    continue
                files.append({"path": rel, "size": size})
                if size == 0 or size > _MAX_SCAN_BYTES:
                    continue
                try:
                    data = fpath.read_bytes()
                except OSError:
                    continue
                if data.startswith(MTSP_MAGIC):
                    mtsp.append({"path": rel, "size": size})
                if fname.startswith("store") or _ZLIB_HEADER_RE.match(data[:2]):
                    for off, chunk in _zlib_chunks(data):
                        n_chunks += 1
                        if chunk.startswith(MTSP_MAGIC):
                            mtsp.append({"path": f"{rel}@{off}", "size": len(chunk), "compressed": True})
                        sources.extend(_msl_sources(chunk, seen_src))
                pos = data.find(MTLB_MAGIC)
                while pos != -1:
                    length = _metallib_extent(data, pos)
                    if length is None:  # stray "MTLB" bytes, not a library header
                        pos = data.find(MTLB_MAGIC, pos + 4)
                        continue
                    blob = data[pos : pos + length]
                    names = _function_names(blob)
                    libraries.append({"path": rel, "offset": pos, "size": length, "function_names": names})
                    for n in names:
                        if n not in function_names:
                            function_names.append(n)
                    for m in _IDENT_RE.finditer(blob):
                        if len(symbols) >= _MAX_SYMBOLS:
                            break
                        s = m.group().decode("ascii")
                        if s not in seen_sym:
                            seen_sym.add(s)
                            symbols.append(s)
                    pos = data.find(MTLB_MAGIC, pos + max(4, length))
                sources.extend(_msl_sources(data, seen_src))

        files.sort(key=lambda f: f["path"])
        return {
            "ok": True,
            "path": str(root),
            "metadata": _json_safe(metadata),
            "files": files,
            "total_bytes": sum(f["size"] for f in files),
            "mtsp_files": mtsp,
            "zlib_chunks": n_chunks,
            "metal_libraries": libraries,
            "function_names": function_names,
            "symbols": symbols,
            "msl_sources": sources,
        }
    except Exception as exc:  # last-resort guard: never raise on a bad bundle
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def capture_gputrace(
    cmd: Sequence[str],
    out_path: str | os.PathLike[str],
    env: Mapping[str, str] | None = None,
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Run `cmd` with Metal capture enabled; the child writes to `$MLX_KDA_GPUTRACE_PATH`.

    The child is expected to call `mx.metal.start_capture(os.environ["MLX_KDA_GPUTRACE_PATH"])`
    (or use `mlx_capture`). Returns the process result plus `inspect_gputrace` output.
    """
    out = Path(out_path)
    child_env = dict(os.environ)
    if env:
        child_env.update(env)
    child_env["MTL_CAPTURE_ENABLED"] = "1"
    child_env["MLX_KDA_GPUTRACE_PATH"] = str(out)
    result: dict[str, Any] = {"ok": False, "out_path": str(out), "returncode": None, "error": None}
    try:
        proc = subprocess.run(list(cmd), env=child_env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        result["error"] = f"timed out after {timeout}s"
        return result
    except OSError as exc:
        result["error"] = f"failed to start: {exc}"
        return result
    result["returncode"] = proc.returncode
    result["stdout"] = proc.stdout[-4000:]
    result["stderr"] = proc.stderr[-4000:]
    result["exists"] = out.exists()
    if proc.returncode != 0:
        result["error"] = f"command exited with {proc.returncode}"
    elif not out.exists():
        result["error"] = "command finished but no capture was written"
    else:
        result["inspect"] = inspect_gputrace(out)
        result["ok"] = bool(result["inspect"].get("ok"))
        if not result["ok"]:
            result["error"] = result["inspect"].get("error")
    return result


def _capture_precheck(out: Path) -> str | None:
    if os.environ.get("MTL_CAPTURE_ENABLED") != "1":
        return "MTL_CAPTURE_ENABLED=1 must be set in the environment before Metal initializes"
    if out.suffix != ".gputrace":
        return "capture path must end with .gputrace"
    if out.exists():
        return f"capture path already exists: {out}"
    return None


@contextlib.contextmanager
def mlx_capture_context(out_path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
    """Context manager around `mx.metal.start_capture`/`stop_capture`.

    Yields a status dict; `status["ok"]` is False (with `error`) when capture could
    not start, in which case the body still runs uncaptured.
    """
    out = Path(out_path)
    status: dict[str, Any] = {"ok": False, "out_path": str(out), "error": None}
    err = _capture_precheck(out)
    started = False
    if err is None:
        try:
            import mlx.core as mx

            out.parent.mkdir(parents=True, exist_ok=True)
            mx.metal.start_capture(str(out))
            started = True
        except Exception as exc:
            err = f"start_capture failed: {type(exc).__name__}: {exc}"
    status["error"] = err
    try:
        yield status
    finally:
        if started:
            try:
                import mlx.core as mx

                mx.synchronize()
                mx.metal.stop_capture()
                status["ok"] = out.exists()
                if not status["ok"]:
                    status["error"] = "stop_capture returned but no bundle was written"
            except Exception as exc:
                status["error"] = f"stop_capture failed: {type(exc).__name__}: {exc}"


def mlx_capture(out_path: str | os.PathLike[str], fn: Callable[[], Any]) -> dict[str, Any]:
    """Run `fn()` inside an in-process MLX Metal capture and inspect the result."""
    with mlx_capture_context(out_path) as status:
        value = fn()
    result = dict(status)
    result["result"] = value
    if status["ok"]:
        result["inspect"] = inspect_gputrace(out_path)
    return result
