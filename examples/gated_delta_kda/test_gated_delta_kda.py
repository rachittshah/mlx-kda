"""Verification and speedup sanity suite for Vector-Gated DeltaNet / KDA."""

from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
EXAMPLES_DIR = HERE.parent
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

from gated_delta_kda import baseline, bench, kernels  # noqa: E402
from gated_delta_kda import task as task_mod  # noqa: E402


def _check_close(y, s, yr, sr, dtype_name: str, y_atol: float | None = None, s_atol: float = 1e-4):
    mx.eval(y, s, yr, sr)
    y32 = np.array(y.astype(mx.float32))
    yr32 = np.array(yr.astype(mx.float32))
    s32 = np.array(s.astype(mx.float32))
    sr32 = np.array(sr.astype(mx.float32))
    assert y32.shape == yr32.shape
    assert s32.shape == sr32.shape
    assert np.all(np.isfinite(y32)) and np.all(np.isfinite(s32))
    if y_atol is None:
        y_atol = 1e-3 if dtype_name in ("bfloat16", "float16") else 1e-5
    np.testing.assert_allclose(y32, yr32, atol=y_atol, rtol=1e-2)
    np.testing.assert_allclose(s32, sr32, atol=s_atol, rtol=1e-3)


@pytest.mark.parametrize("seed", [42, 1337, 9999])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
@pytest.mark.parametrize("workload_idx", [0, 1, 2, 3, 4, 5, 6])
def test_task_workloads_unseen_seeds(workload_idx: int, dtype: str, seed: int):
    t = task_mod.get_task()
    w = t.workloads[workload_idx]
    p = dict(w.params)
    p["dtype"] = dtype
    ins = t.make_inputs(p, seed)
    y, s = kernels.gated_delta_kda(*ins)
    yr, sr = baseline.reference_gated_delta(*ins)
    assert y.dtype == getattr(mx, dtype)
    assert s.dtype == ins[5].dtype
    _check_close(y, s, yr, sr, dtype)


@pytest.mark.parametrize("seed", [42, 1337])
def test_long_sequence_stability(seed: int):
    for T in (256, 512):
        for dtype in ("bfloat16", "float32"):
            p = dict(B=1, T=T, Hk=2, Hv=8, Dk=128, Dv=128, dtype=dtype, vector_gate=True)
            ins = baseline.make_inputs(p, seed)
            y, s = kernels.gated_delta_kda(*ins)
            yr, sr = baseline.reference_gated_delta(*ins)
            _check_close(y, s, yr, sr, dtype, y_atol=1.5e-3 if dtype == "bfloat16" else 1e-5)


@pytest.mark.parametrize(
    "Dk,Dv,Hk,Hv,T,vec_gate,masked",
    [
        (32, 20, 1, 2, 5, True, False),
        (48, 33, 2, 4, 7, True, True),
        (64, 1, 1, 4, 5, True, False),
        (64, 64, 2, 8, 37, True, True),
        (96, 70, 2, 4, 9, True, True),
        (128, 7, 2, 2, 1, True, False),
        (128, 100, 2, 4, 19, True, True),
        (128, 96, 2, 4, 9, False, True),
        (256, 128, 1, 8, 17, True, False),
        (256, 4, 1, 1, 1, True, False),
        (128, 1, 1, 1, 1, False, True),
    ],
)
def test_edge_shapes_masks_and_tiny_buffers(Dk, Dv, Hk, Hv, T, vec_gate, masked):
    for dtype in ("bfloat16", "float32"):
        p = dict(B=2, T=T, Hk=Hk, Hv=Hv, Dk=Dk, Dv=Dv, dtype=dtype, vector_gate=vec_gate, masked=masked)
        ins = baseline.make_inputs(p, 123)
        y, s = kernels.gated_delta_kda(*ins)
        yr, sr = baseline.reference_gated_delta(*ins)
        _check_close(y, s, yr, sr, dtype)


def test_explicit_mask_zeroes_y_and_preserves_state_exact():
    p = dict(B=3, T=6, Hk=2, Hv=4, Dk=128, Dv=100, dtype="bfloat16", vector_gate=True)
    q, k, v, g, beta, state, _ = baseline.make_inputs(p, 77)
    # Row 0: holes in middle; Row 1: completely masked; Row 2: unmasked.
    mask = mx.array([
        [False, True, False, True, False, True],
        [False, False, False, False, False, False],
        [True, True, True, True, True, True],
    ])
    y, s = kernels.gated_delta_kda(q, k, v, g, beta, state, mask)
    yr, sr = baseline.reference_gated_delta(q, k, v, g, beta, state, mask)
    _check_close(y, s, yr, sr, "bfloat16")
    mx.eval(y, s, state)
    assert float(mx.abs(y[1]).max().item()) == 0.0
    assert mx.array_equal(s[1], state[1]).item() is True
    assert float(mx.abs(y[0, 0]).max().item()) == 0.0
    assert float(mx.abs(y[0, 2]).max().item()) == 0.0


def test_t1_mask_and_t0_empty():
    p = dict(B=2, T=1, Hk=2, Hv=4, Dk=128, Dv=64, dtype="bfloat16", vector_gate=True)
    q, k, v, g, beta, state, _ = baseline.make_inputs(p, 9)
    mask = mx.array([[True], [False]])
    y, s = kernels.gated_delta_kda(q, k, v, g, beta, state, mask)
    yr, sr = baseline.reference_gated_delta(q, k, v, g, beta, state, mask)
    _check_close(y, s, yr, sr, "bfloat16")
    assert float(mx.abs(y[1]).max().item()) == 0.0
    assert mx.array_equal(s[1], state[1]).item() is True

    y0, s0 = kernels.gated_delta_kda(q[:, :0], k[:, :0], v[:, :0], g[:, :0], beta[:, :0], state)
    assert y0.shape == (2, 0, 4, 64)
    assert mx.array_equal(s0, state).item() is True

    yb0, sb0 = kernels.gated_delta_kda(q[:0], k[:0], v[:0], g[:0], beta[:0], state[:0])
    assert yb0.shape == (0, 1, 4, 64)
    assert sb0.shape == (0, 4, 64, 128)

    yd0, sd0 = kernels.gated_delta_kda(q, k, v[..., :0], g, beta, state[:, :, :0, :])
    assert yd0.shape == (2, 1, 4, 0)
    assert sd0.shape == (2, 4, 0, 128)


def test_float32_beta_precision_preserved_and_cache_safe():
    """Passing float32 beta with bfloat16 q/k/v must not truncate beta to bfloat16."""
    p = dict(B=2, T=64, Hk=2, Hv=8, Dk=128, Dv=128, dtype="bfloat16", vector_gate=True)
    q, k, v, g, beta_bf16, state, _ = baseline.make_inputs(p, 1337)
    beta_f32 = mx.sigmoid(mx.random.normal(beta_bf16.shape, key=mx.random.key(555)).astype(mx.float32))
    mx.eval(beta_f32)

    yc, sc = kernels.gated_delta_kda(q, k, v, g, beta_f32, state)
    yb, sb = baseline.baseline_gated_delta(q, k, v, g, beta_f32, state)
    yr, sr = baseline.reference_gated_delta(q, k, v, g, beta_f32, state)
    _check_close(yc, sc, yr, sr, "bfloat16", s_atol=1e-5)
    mx.eval(sc, sb)
    assert float(mx.abs(sc.astype(mx.float32) - sb.astype(mx.float32)).max().item()) < 1e-5

    # Switching back to bfloat16 beta on the same cached dispatch plan stays exact.
    yc2, sc2 = kernels.gated_delta_kda(q, k, v, g, beta_bf16, state)
    yr2, sr2 = baseline.reference_gated_delta(q, k, v, g, beta_bf16, state)
    _check_close(yc2, sc2, yr2, sr2, "bfloat16")


def test_unaligned_element_offset_views():
    """Packed vector loads must handle contiguous slices starting at odd element offsets."""
    p = dict(B=1, T=8, Hk=2, Hv=4, Dk=128, Dv=64, dtype="bfloat16", vector_gate=True)
    ins = baseline.make_inputs(p, 2026)
    yr, sr = baseline.reference_gated_delta(*ins)
    for offset in (1, 3):
        shifted = []
        for x in ins:
            if x is None:
                shifted.append(None)
                continue
            flat = x.reshape(-1)
            pad = mx.full((offset,), 7.0 if x.dtype != mx.bool_ else False, dtype=x.dtype)
            buf = mx.concatenate([pad, flat, pad])
            mx.eval(buf)
            shifted.append(buf[offset : offset + flat.size].reshape(x.shape))
        y, s = kernels.gated_delta_kda(*shifted)
        _check_close(y, s, yr, sr, "bfloat16")


def test_upstream_patch_applies_and_runs_cleanly(tmp_path):
    """upstream_mlx_lm.patch must apply with --fuzz=0 and match unpatched mlx-lm."""
    import importlib.util
    import shutil
    import subprocess
    import mlx_lm.models.gated_delta as upstream_gd

    target = tmp_path / "mlx_lm" / "models"
    target.mkdir(parents=True)
    dst = target / "gated_delta.py"
    shutil.copy2(Path(upstream_gd.__file__), dst)

    proc = subprocess.run(
        ["patch", "-p1", "--fuzz=0", "-i", str(HERE / "upstream_mlx_lm.patch")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout

    spec = importlib.util.spec_from_file_location("patched_mlx_lm_gdn", str(dst))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for p in (
        dict(B=1, T=16, Hk=4, Hv=16, Dk=128, Dv=128, dtype="bfloat16", vector_gate=False, masked=False),
        dict(B=1, T=32, Hk=4, Hv=16, Dk=128, Dv=128, dtype="bfloat16", vector_gate=True, masked=False),
        dict(B=2, T=19, Hk=2, Hv=4, Dk=128, Dv=100, dtype="bfloat16", vector_gate=True, masked=True),
    ):
        ins = baseline.make_inputs(p, 888)
        yp, sp = mod.gated_delta_kernel(*ins)
        yo, so = upstream_gd.gated_delta_kernel(*ins)
        mx.eval(yp, sp, yo, so)
        assert float(mx.abs(yp.astype(mx.float32) - yo.astype(mx.float32)).max().item()) < 2e-3
        assert float(mx.abs(sp.astype(mx.float32) - so.astype(mx.float32)).max().item()) < 1e-4

    # float32 beta parity and T=0 empty sequence safety on patched module.
    q, k, v, g, b_bf, st, _ = baseline.make_inputs(
        dict(B=1, T=32, Hk=2, Hv=4, Dk=128, Dv=64, dtype="bfloat16", vector_gate=True), 1337
    )
    b_f32 = mx.sigmoid(mx.random.normal(b_bf.shape, key=mx.random.key(555)).astype(mx.float32))
    yp_b, sp_b = mod.gated_delta_kernel(q, k, v, g, b_f32, st)
    yo_b, so_b = upstream_gd.gated_delta_kernel(q, k, v, g, b_f32, st)
    mx.eval(yp_b, sp_b, yo_b, so_b)
    assert float(mx.abs(sp_b.astype(mx.float32) - so_b.astype(mx.float32)).max().item()) < 1e-5

    yp0, sp0 = mod.gated_delta_kernel(q[:, :0], k[:, :0], v[:, :0], g[:, :0], b_bf[:, :0], st)
    mx.eval(yp0, sp0)
    assert yp0.shape == (1, 0, 4, 64)
    assert mx.array_equal(sp0, st).item() is True


def test_strided_and_transposed_views():
    p = dict(B=2, T=17, Hk=2, Hv=8, Dk=128, Dv=96, dtype="bfloat16", vector_gate=True, masked=True)
    ins = baseline.make_inputs(p, 55)
    yr, sr = baseline.reference_gated_delta(*ins)

    def strided(x):
        if x is None or x.ndim < 1:
            return x
        big = mx.stack([x, mx.full(x.shape, 99.0 if x.dtype != mx.bool_ else True, dtype=x.dtype)], axis=-1)
        big = big.reshape(*x.shape[:-1], 2 * x.shape[-1])
        mx.eval(big)
        return big[..., ::2]

    def transposed(x):
        if x is None or x.ndim < 2:
            return x
        t = mx.contiguous(mx.swapaxes(x, -1, -2))
        mx.eval(t)
        return mx.swapaxes(t, -1, -2)

    for maker in (strided, transposed):
        view_ins = tuple(maker(x) for x in ins)
        y, s = kernels.gated_delta_kda(*view_ins)
        _check_close(y, s, yr, sr, "bfloat16")


def test_canary_guard_buffers_untouched():
    p = dict(B=1, T=8, Hk=2, Hv=4, Dk=64, Dv=64, dtype="bfloat16", vector_gate=True)
    ins = baseline.make_inputs(p, 11)
    yr, sr = baseline.reference_gated_delta(*ins)
    pad = 64
    backings = []
    guarded = []
    for x in ins:
        if x is None or x.dtype == mx.bool_:
            guarded.append(x)
            continue
        guard = mx.full((pad,), float("nan"), dtype=x.dtype)
        backing = mx.concatenate([guard, x.reshape(-1), guard])
        mx.eval(backing)
        backings.append((backing, x.size))
        guarded.append(backing[pad : pad + x.size].reshape(x.shape))

    y, s = kernels.gated_delta_kda(*guarded)
    _check_close(y, s, yr, sr, "bfloat16")
    for backing, n in backings:
        arr = np.array(backing.astype(mx.float32))
        assert np.all(np.isnan(arr[:pad]))
        assert np.all(np.isnan(arr[pad + n :]))


def test_mixed_dtypes_and_bfloat_state():
    p = dict(B=1, T=12, Hk=2, Hv=4, Dk=128, Dv=64, dtype="bfloat16", g_dtype="bfloat16", state_dtype="bfloat16")
    ins = baseline.make_inputs(p, 5)
    y, s = kernels.gated_delta_kda(*ins)
    yb, sb = baseline.baseline_gated_delta(*ins)
    yr, sr = baseline.reference_gated_delta(*ins)
    # State in bfloat16 matches stock precision (~3e-3 from bf16 state rounding).
    _check_close(y, s, yr, sr, "bfloat16", y_atol=3e-3, s_atol=5e-3)
    mx.eval(s, sb)
    assert float(mx.abs(s.astype(mx.float32) - sb.astype(mx.float32)).max().item()) < 5e-3


def test_metal_kernel_actually_executes_without_baseline_fallback(monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("baseline_gated_delta should never be called")

    monkeypatch.setattr(baseline, "baseline_gated_delta", boom)
    called_ops = []
    orig_ops = kernels._gated_delta_ops

    def spy_ops(*a, **kw):
        called_ops.append(True)
        return orig_ops(*a, **kw)

    monkeypatch.setattr(kernels, "_gated_delta_ops", spy_ops)
    for w in task_mod.get_task().workloads:
        ins = baseline.make_inputs(w.params, 0)
        y, s = kernels.gated_delta_kda(*ins)
        mx.eval(y, s)
    assert called_ops == []

    # Small Dk=12 cleanly exercises the ops fallback.
    ins_small = baseline.make_inputs(dict(B=1, T=3, Hk=1, Hv=2, Dk=12, Dv=8, dtype="float32"), 0)
    y_sm, s_sm = kernels.gated_delta_kda(*ins_small)
    yr_sm, sr_sm = baseline.reference_gated_delta(*ins_small)
    _check_close(y_sm, s_sm, yr_sm, sr_sm, "float32")
    assert len(called_ops) == 1


def test_speedup_sanity_under_gpu_lock():
    ins = baseline.make_inputs(dict(B=1, T=256, Hk=4, Hv=16, Dk=128, Dv=128, dtype="bfloat16"), 0)
    r = bench.bench_pair(
        {"base": baseline.baseline_gated_delta, "kda": kernels.gated_delta_kda},
        ins,
        ins[5].nbytes + ins[2].nbytes,
        modes=("warm",),
        bursts=2,
        rounds=3,
    )
    speedup = r[("base", "warm")] / r[("kda", "warm")]
    assert speedup >= 1.5, f"expected >= 1.5x warm speedup on prefill_t256, got {speedup:.2f}x"
