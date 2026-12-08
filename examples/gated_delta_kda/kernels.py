"""Optimized register-tiled Metal kernels for Vector-Gated DeltaNet / KDA.

This replaces the generic ``_make_gated_delta_kernel`` fallback in
``mlx_lm.models.gated_delta`` for vector gates (``g: [B, T, Hv, Dk]``),
scalar gates (``g: [B, T, Hv]``), padded sequences (``mask: [B, T]``),
and general ``Dk`` / ``Dv`` shapes.

Design
------
A 32-lane SIMD-group is partitioned into ``32 / LPR`` lane groups. Each group
of ``LPR`` lanes splits the ``Dk`` axis into slices of ``VPL = Dk / LPR``
contiguous key columns, and each lane owns ``RPL`` consecutive value rows.
A lane keeps ``RPL * VPL`` float32 state elements in registers for the full
recurrence and reuses every ``q``, ``k``, and ``g`` value it loads across all
``RPL`` rows.

For ``Dk = 128`` on Apple M4 Max, ``LPR = 16, RPL = 4`` gives ``VPL = 8`` key
columns and ``32`` state floats per lane (``8`` value rows per SIMD-group):
- ``q``, ``k``, and ``g`` reloads drop by ``32 * RPL / LPR = 8x`` vs the
  stock 1-row-per-SIMD-group fallback, and ``4x`` vs loading per row.
- Cross-lane reductions drop from two 32-lane ``simd_sum`` calls per row to
  two 4-level ``simd_shuffle_xor`` trees packed into ``float4`` vectors.
- Memory traffic uses 4-wide ``packed_float4`` / ``packed_half4`` /
  ``packed_bfloat4`` loads and stores (native Metal ``bfloat``), and ``T == 1``
  emits loop-free decode source.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, replace
from typing import Optional, Tuple

import mlx.core as mx

__all__ = [
    "Tile",
    "DECODE_TILE",
    "PREFILL_TILE",
    "select_tile",
    "dispatch_info",
    "build_dispatch_msl",
    "gated_delta_kda",
    "gated_delta",
]


@dataclass(frozen=True)
class Tile:
    """Compile-time tiling and codegen configuration."""

    lpr: int = 16  # lanes per value row (4, 8, 16, or 32)
    rpl: int = 4  # value rows per lane (BDV register tile)
    sgt: int = 4  # simdgroups per threadgroup
    dual: bool = False  # optional one-pass y = S'q + delta*(k.q) (slower in sweep)
    nacc: int = 0  # 0 = scalar FMA chain, >0 = float4 FMA chains, -1 = dot()
    vload: bool = True  # 4-wide packed vector loads/stores
    pack: bool = True  # pack reduction scalars into float4 before shuffling
    pipe: bool = False  # software-pipeline next-step loads
    vy4: bool = True  # 4-wide v load and y store when RPL % 4 == 0 and unpadded
    kqsum: bool = False  # dual-mode only: simd_sum for k.q
    ssum: bool = True  # LPR == 32 only: simd_sum instead of 5 shuffle levels
    bfn: bool = True  # native bfloat4 conversion instead of bit-shift unpack
    t1: bool = True  # loop-free decode specialization when T == 1
    math: str = "safe"  # Metal math_mode


# Tuned defaults on Apple M4 Max (32-core GPU, MLX 0.32.5).
# Keeping state floats per lane at 32 avoids the register-spill cliff at 80+.
DECODE_TILE = Tile(lpr=16, rpl=4, sgt=4)
PREFILL_TILE = Tile(lpr=16, rpl=4, sgt=4)

_CAP_DECODE = 48
_CAP_PREFILL = 64

_HAS_METAL = mx.metal.is_available()
_GPU_DEVICE = mx.gpu

_DTYPE_TAGS = ((mx.float32, "f32"), (mx.float16, "f16"), (mx.bfloat16, "bf16"))
_MSL_TYPES = {"f32": "float", "f16": "half", "bf16": "bfloat16_t"}


def _tag(dtype: mx.Dtype) -> Optional[str]:
    for dt, tag in _DTYPE_TAGS:
        if dtype == dt:
            return tag
    return None


def _fit_tile(tile: Tile, Dk: int, Dv: int) -> Tile:
    """Legalize LPR and RPL so VPL is a multiple of 4 and rows fit Dv."""
    lpr = tile.lpr
    while lpr > 1 and (Dk % lpr != 0 or (Dk // lpr) % 4 != 0):
        lpr //= 2
    rpl = tile.rpl
    while rpl > 1 and ((32 // lpr) * rpl) // 2 >= Dv:
        rpl //= 2
    if lpr == tile.lpr and rpl == tile.rpl:
        return tile
    return replace(tile, lpr=lpr, rpl=rpl)


def select_tile(B: int, T: int, Hv: int, Dv: int, Dk: int) -> Tile:
    """Shape-only dispatch rule (never keyed on benchmark names).

    Targets 8 key columns per lane when possible (so Dk=64, 128, 256 select
    LPR=8, 16, 32 respectively), then packs up to 4 value rows per lane under
    the 32-to-64 float register budget.
    """
    lpr = 1
    for cand in (32, 16, 8, 4):
        if Dk % cand == 0 and (Dk // cand) % 4 == 0 and Dk // cand >= 8:
            lpr = cand
            break
    if lpr == 1:
        for cand in (32, 16, 8, 4, 2):
            if Dk % cand == 0 and (Dk // cand) % 4 == 0:
                lpr = cand
                break
    vpl = Dk // lpr
    base = DECODE_TILE if T == 1 else PREFILL_TILE
    cap = _CAP_DECODE if T == 1 else _CAP_PREFILL
    rpl = 4 if 4 * vpl <= cap else (2 if 2 * vpl <= cap else 1)
    return _fit_tile(replace(base, lpr=lpr, rpl=rpl), Dk, Dv)


def _load4(ptr: str, tag: str, vload: bool, bfn: bool = True) -> str:
    if not vload:
        return (
            f"float4(static_cast<float>(({ptr})[0]), static_cast<float>(({ptr})[1]), "
            f"static_cast<float>(({ptr})[2]), static_cast<float>(({ptr})[3]))"
        )
    if tag == "f32":
        return f"float4(*reinterpret_cast<const device packed_float4*>({ptr}))"
    if tag == "f16":
        return f"float4(half4(*reinterpret_cast<const device packed_half4*>({ptr})))"
    if bfn:
        return f"float4(bfloat4(*reinterpret_cast<const device packed_bfloat4*>({ptr})))"
    return (
        "as_type<float4>(uint4(ushort4(*reinterpret_cast<const device "
        f"packed_ushort4*>({ptr}))) << 16)"
    )


def _store4(ptr: str, tag: str, val: str, vload: bool, elem: str = "StT") -> str:
    if vload and tag == "f32":
        return f"*reinterpret_cast<device packed_float4*>({ptr}) = {val};"
    if vload and tag == "f16":
        return f"*reinterpret_cast<device packed_half4*>({ptr}) = half4({val});"
    if vload and tag == "bf16":
        return f"*reinterpret_cast<device packed_bfloat4*>({ptr}) = bfloat4({val});"
    return " ".join(f"({ptr})[{i}] = static_cast<{elem}>({val}[{i}]);" for i in range(4))


def _source(
    tile: Tile,
    Dk: int,
    in_tag: str,
    g_tag: str,
    st_tag: str,
    vector_gate: bool,
    has_mask: bool,
    pad: bool,
    decode: bool,
    v4: bool,
) -> str:
    lpr, rpl = tile.lpr, tile.rpl
    ld = lambda ptr, tag: _load4(ptr, tag, tile.vload, tile.bfn)  # noqa: E731
    vpl = Dk // lpr
    assert Dk % lpr == 0 and vpl % 4 == 0, (Dk, lpr)
    nc = vpl // 4
    levels = []
    m = 1
    while m < lpr:
        levels.append(m)
        m *= 2

    lines: list[str] = []
    add = lines.append
    uid = [0]
    tn = "1" if decode else "T"
    tv = "0" if decode else "t"

    add(f"constexpr int LPR = {lpr}; constexpr int RPL = {rpl}; constexpr int Dk = {Dk};")
    add("constexpr int VPL = Dk / LPR; constexpr int RPS = (32 / LPR) * RPL;")
    add("uint n = thread_position_in_grid.z;")
    add("uint b_idx = n / Hv; uint hv_idx = n % Hv; uint hk_idx = hv_idx / (Hv / Hk);")
    add("uint lane = thread_index_in_simdgroup;")
    add("uint lir = lane % LPR;")
    add("uint rbase = thread_position_in_grid.y * RPS + (lane / LPR) * RPL;")
    for r in range(rpl):
        if pad:
            add(f"bool ok{r} = (rbase + {r}) < uint(Dv);")
            add(f"uint row{r} = min(rbase + {r}, uint(Dv - 1));")
        else:
            add(f"uint row{r} = rbase + {r};")

    add(f"auto q_ = q + (b_idx * {tn} * Hk + hk_idx) * Dk + lir * VPL;")
    add(f"auto k_ = k + (b_idx * {tn} * Hk + hk_idx) * Dk + lir * VPL;")
    if vector_gate:
        add(f"auto g_ = g + (b_idx * {tn} * Hv + hv_idx) * Dk + lir * VPL;")
    else:
        add(f"auto g_ = g + b_idx * {tn} * Hv + hv_idx;")
    add(f"auto v_ = v + (b_idx * {tn} * Hv + hv_idx) * Dv;")
    add(f"auto y_ = y + (b_idx * {tn} * Hv + hv_idx) * Dv;")
    add(f"auto beta_ = beta + b_idx * {tn} * Hv + hv_idx;")

    for r in range(rpl):
        add(f"auto si{r} = state_in + (n * Dv + row{r}) * Dk + lir * VPL;")
        for c in range(nc):
            add(f"float4 s{r}_{c} = {ld(f'si{r} + {4 * c}', st_tag)};")

    def emit_loads(suffix: str, ptr_off: str) -> None:
        for c in range(nc):
            if vector_gate:
                add(f"float4 g{suffix}{c} = {ld(f'g_ + {ptr_off}{4 * c}', g_tag)};")
            add(f"float4 k{suffix}{c} = {ld(f'k_ + {ptr_off}{4 * c}', in_tag)};")
            add(f"float4 q{suffix}{c} = {ld(f'q_ + {ptr_off}{4 * c}', in_tag)};")

    def dot(name: str, a: str, b: str) -> None:
        if tile.nacc == 0:
            terms = [(c, e) for c in range(nc) for e in "xyzw"]
            c0, e0 = terms[0]
            add(f"float {name} = {a}{c0}.{e0} * {b}{c0}.{e0};")
            for c, e in terms[1:]:
                add(f"{name} = fma({a}{c}.{e}, {b}{c}.{e}, {name});")
            return
        if tile.nacc < 0:
            add(f"float {name} = " + " + ".join(f"dot({a}{c}, {b}{c})" for c in range(nc)) + ";")
            return
        na = max(1, min(tile.nacc, nc))
        for c in range(nc):
            idx = c % na
            if c < na:
                add(f"float4 {name}_{idx} = {a}{c} * {b}{c};")
            else:
                add(f"{name}_{idx} = fma({a}{c}, {b}{c}, {name}_{idx});")
        names = [f"{name}_{i}" for i in range(na)]
        while len(names) > 1:
            nxt = []
            for i in range(0, len(names), 2):
                if i + 1 < len(names):
                    add(f"{names[i]} += {names[i + 1]};")
                nxt.append(names[i])
            names = nxt
        add(f"float2 {name}_h = {names[0]}.xy + {names[0]}.zw;")
        add(f"float {name} = {name}_h.x + {name}_h.y;")

    def reduce(names: list[str]) -> None:
        if not levels:
            return
        full = tile.ssum and lpr == 32

        def fold(expr: str) -> None:
            if full:
                add(f"{expr} = simd_sum({expr});")
            else:
                for lv in levels:
                    add(f"{expr} += simd_shuffle_xor({expr}, ushort({lv}));")

        if not tile.pack:
            for nm in names:
                fold(nm)
            return
        for i in range(0, len(names), 4):
            grp = names[i : i + 4]
            if len(grp) == 1:
                fold(grp[0])
                continue
            w = 2 if len(grp) == 2 else 4
            vals = grp + ["0.0f"] * (w - len(grp))
            reg = f"R{uid[0]}"
            uid[0] += 1
            add(f"float{w} {reg} = float{w}({', '.join(vals)});")
            fold(reg)
            for j, nm in enumerate(grp):
                add(f"{nm} = {reg}[{j}];")

    def guard(r: int) -> str:
        return "lir == 0" + (f" && ok{r}" if pad else "")

    pipe = tile.pipe and not decode
    if pipe:
        emit_loads("n", "")

    add("{" if decode else "for (int t = 0; t < T; ++t) {")
    if pipe:
        for c in range(nc):
            if vector_gate:
                add(f"float4 g{c} = gn{c};")
            add(f"float4 k{c} = kn{c}; float4 q{c} = qn{c};")
        add("uint adv = (t + 1 < T) ? 1u : 0u;")
        for c in range(nc):
            if vector_gate:
                add(f"gn{c} = {ld(f'g_ + adv * (Hv * Dk) + {4 * c}', g_tag)};")
            add(f"kn{c} = {ld(f'k_ + adv * (Hk * Dk) + {4 * c}', in_tag)};")
            add(f"qn{c} = {ld(f'q_ + adv * (Hk * Dk) + {4 * c}', in_tag)};")

    if has_mask:
        add(f"if (mask[b_idx * {tn} + {tv}]) {{")
    if not pipe:
        emit_loads("", "")
    if not vector_gate:
        add("float gs = static_cast<float>(g_[0]);")
    add("float bt = static_cast<float>(beta_[0]);")

    if v4:
        for j in range(rpl // 4):
            add(f"float4 vv{j} = {ld(f'v_ + row{4 * j}', in_tag)};")
        for r in range(rpl):
            add(f"float v{r} = vv{r // 4}[{r % 4}];")
    else:
        for r in range(rpl):
            add(f"float v{r} = static_cast<float>(v_[row{r}]);")

    gate = (lambda c: f"g{c}") if vector_gate else (lambda c: "gs")

    if tile.dual:
        dot("pkq", "k", "q")
        for r in range(rpl):
            for c in range(nc):
                add(f"s{r}_{c} *= {gate(c)};")
            dot(f"pk{r}", f"s{r}_", "k")
            dot(f"pq{r}", f"s{r}_", "q")
        red = []
        for r in range(rpl):
            red += [f"pk{r}", f"pq{r}"]
        if tile.kqsum:
            add(f"pkq = simd_sum(pkq) * {lpr / 32.0!r}f;")
            reduce(red)
        else:
            reduce(red + ["pkq"])
        for r in range(rpl):
            add(f"float d{r} = (v{r} - pk{r}) * bt;")
            add(f"float y{r} = fma(d{r}, pkq, pq{r});")
            for c in range(nc):
                add(f"s{r}_{c} = fma(k{c}, float4(d{r}), s{r}_{c});")
    else:
        for r in range(rpl):
            for c in range(nc):
                add(f"s{r}_{c} *= {gate(c)};")
            dot(f"pk{r}", f"s{r}_", "k")
        reduce([f"pk{r}" for r in range(rpl)])
        for r in range(rpl):
            add(f"float d{r} = (v{r} - pk{r}) * bt;")
            for c in range(nc):
                add(f"s{r}_{c} = fma(k{c}, float4(d{r}), s{r}_{c});")
            dot(f"y{r}", f"s{r}_", "q")
        reduce([f"y{r}" for r in range(rpl)])

    def store_y(vals: list[str]) -> None:
        if v4:
            add("if (lir == 0) {")
            for j in range(rpl // 4):
                add(
                    _store4(
                        f"y_ + row{4 * j}",
                        in_tag,
                        f"float4({', '.join(vals[4 * j : 4 * j + 4])})",
                        tile.vload,
                        "InT",
                    )
                )
            add("}")
        else:
            for r in range(rpl):
                add(f"if ({guard(r)}) y_[row{r}] = static_cast<InT>({vals[r]});")

    store_y([f"y{r}" for r in range(rpl)])
    if has_mask:
        add("} else {")
        store_y(["0.0f"] * rpl)
        add("}")
    if not decode:
        add("q_ += Hk * Dk; k_ += Hk * Dk; v_ += Hv * Dv; y_ += Hv * Dv; beta_ += Hv;")
        add("g_ += Hv * Dk;" if vector_gate else "g_ += Hv;")
    add("}")

    for r in range(rpl):
        add(f"auto so{r} = state_out + (n * Dv + row{r}) * Dk + lir * VPL;")
        if pad:
            add(f"if (ok{r}) {{")
        for c in range(nc):
            add(_store4(f"so{r} + {4 * c}", st_tag, f"s{r}_{c}", tile.vload))
        if pad:
            add("}")
    return "\n".join("        " + ln for ln in lines)


@functools.lru_cache(maxsize=None)
def _kernel(
    tile: Tile,
    Dk: int,
    in_tag: str,
    g_tag: str,
    st_tag: str,
    vector_gate: bool,
    has_mask: bool,
    pad: bool,
    decode: bool,
    v4: bool,
):
    src = _source(tile, Dk, in_tag, g_tag, st_tag, vector_gate, has_mask, pad, decode, v4)
    name = (
        f"kda_gdn_l{tile.lpr}r{tile.rpl}"
        f"d{int(tile.dual)}a{str(tile.nacc).replace('-', 'm')}v{int(tile.vload)}p{int(tile.pack)}"
        f"s{int(tile.pipe)}q{int(tile.kqsum)}u{int(tile.ssum)}b{int(tile.bfn)}"
        f"_{tile.math}_k{Dk}_{in_tag}_{g_tag}_{st_tag}"
        f"_{'vg' if vector_gate else 'sg'}{'_m' if has_mask else ''}"
        f"{'_pad' if pad else ''}{'_t1' if decode else ''}{'_v4' if v4 else ''}"
    )
    inputs = ["q", "k", "v", "g", "beta", "state_in", "T"]
    if has_mask:
        inputs.append("mask")
    kwargs = {}
    if tile.math != "safe":
        kwargs["compile_options"] = {"math_mode": tile.math}
    return mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=["y", "state_out"],
        source=src,
        **kwargs,
    )


def _gated_delta_ops(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
    mask: Optional[mx.array] = None,
) -> Tuple[mx.array, mx.array]:
    """Pure MLX fallback in float32 for unsupported device/shapes."""
    f32 = mx.float32
    B, T, Hk, Dk = k.shape
    Hv, Dv = v.shape[2:]
    if T == 0:
        return mx.zeros((B, 0, Hv, Dv), dtype=q.dtype), state
    rep = Hv // Hk
    qf, kf = q.astype(f32), k.astype(f32)
    if rep > 1:
        qf = mx.repeat(qf, rep, axis=2)
        kf = mx.repeat(kf, rep, axis=2)
    vf, gf, bf, s = v.astype(f32), g.astype(f32), beta.astype(f32), state.astype(f32)
    ys = []
    for t in range(T):
        gt = gf[:, t]
        decay = gt[..., None, None] if gt.ndim == 2 else gt[..., None, :]
        s_new = s * decay
        kv = (s_new * kf[:, t, :, None, :]).sum(-1)
        delta = (vf[:, t] - kv) * bf[:, t, :, None]
        s_new = s_new + delta[..., None] * kf[:, t, :, None, :]
        yt = (s_new * qf[:, t, :, None, :]).sum(-1)
        if mask is not None:
            mt = mask[:, t]
            s = mx.where(mt[:, None, None, None], s_new, s)
            yt = mx.where(mt[:, None, None], yt, 0.0)
        else:
            s = s_new
        ys.append(yt)
    return mx.stack(ys, axis=1).astype(q.dtype), s.astype(state.dtype)


@functools.lru_cache(maxsize=512)
def _cached_plan(
    B: int,
    is_t1: bool,
    Hk: int,
    Hv: int,
    Dk: int,
    Dv: int,
    in_dtype: mx.Dtype,
    g_dtype: mx.Dtype,
    st_dtype: mx.Dtype,
    vec_gate: bool,
    has_mask: bool,
    v_ge_8: bool,
):
    """Pre-resolve Metal kernel handle, template args, and grid/threadgroup once per shape+dtype."""
    in_tag, g_tag, st_tag = _tag(in_dtype), _tag(g_dtype), _tag(st_dtype)
    if None in (in_tag, g_tag, st_tag):
        return None
    use_tile = select_tile(B, 1 if is_t1 else 2, Hv, Dv, Dk)
    rps = (32 // use_tile.lpr) * use_tile.rpl
    grid_y = -(-Dv // rps)
    pad = Dv % rps != 0
    v4 = use_tile.vy4 and use_tile.vload and use_tile.rpl % 4 == 0 and not pad and v_ge_8
    kernel = _kernel(
        use_tile,
        Dk,
        in_tag,
        g_tag,
        st_tag,
        vec_gate,
        has_mask,
        pad,
        is_t1 and use_tile.t1,
        v4,
    )
    # Keep total threadgroups >= 32 (one wave across 32 GPU cores) when grid_y * B * Hv allows it.
    max_tgy_for_wave = max(1, (grid_y * B * Hv) // 32)
    tg_y = max(1, min(use_tile.sgt, grid_y, max_tgy_for_wave))
    template = [
        ("InT", in_dtype),
        ("StT", st_dtype),
        ("Dv", Dv),
        ("Hk", Hk),
        ("Hv", Hv),
    ]
    out_dtypes = [in_dtype, st_dtype]
    return kernel, template, (32, grid_y, B * Hv), (32, tg_y, 1), out_dtypes


def gated_delta_kda(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array,
    mask: Optional[mx.array] = None,
    *,
    tile: Optional[Tile] = None,
) -> Tuple[mx.array, mx.array]:
    """Optimized drop-in replacement for ``mlx_lm.models.gated_delta.gated_delta_kernel``."""
    B, T, Hk, Dk = k.shape
    Hv, Dv = v.shape[2:]
    if Hv % Hk != 0:
        raise ValueError(f"Hv={Hv} must be a multiple of Hk={Hk}")
    if g.ndim not in (3, 4):
        raise ValueError(f"Unsupported gating shape {g.shape}")
    if B == 0 or T == 0 or Dv == 0:
        return mx.zeros((B, T, Hv, Dv), dtype=q.dtype), state

    if (
        not _HAS_METAL
        or mx.default_device() != _GPU_DEVICE
        or Dk < 16
        or Dk % 4 != 0
    ):
        return _gated_delta_ops(q, k, v, g, beta, state, mask)

    in_dtype = q.dtype
    st_dtype = state.dtype
    if k.dtype != in_dtype:
        k = k.astype(in_dtype)
    if v.dtype != in_dtype:
        v = v.astype(in_dtype)
    if _tag(beta.dtype) is None:
        beta = beta.astype(mx.float32)
    if mask is not None and mask.dtype != mx.bool_:
        mask = mask.astype(mx.bool_)

    vec_gate = g.ndim == 4
    has_mask = mask is not None

    if tile is None:
        plan = _cached_plan(
            B, T == 1, Hk, Hv, Dk, Dv, in_dtype, g.dtype, st_dtype, vec_gate, has_mask, v.size >= 8
        )
        if plan is None:
            return _gated_delta_ops(q, k, v, g, beta, state, mask)
        kernel, template, grid, tg, out_dtypes = plan
    else:
        in_tag, g_tag, st_tag = _tag(in_dtype), _tag(g.dtype), _tag(st_dtype)
        if None in (in_tag, g_tag, st_tag):
            return _gated_delta_ops(q, k, v, g, beta, state, mask)
        use_tile = _fit_tile(tile, Dk, Dv)
        rps = (32 // use_tile.lpr) * use_tile.rpl
        grid_y = -(-Dv // rps)
        pad = Dv % rps != 0
        v4 = use_tile.vy4 and use_tile.vload and use_tile.rpl % 4 == 0 and not pad and v.size >= 8
        kernel = _kernel(
            use_tile,
            Dk,
            in_tag,
            g_tag,
            st_tag,
            vec_gate,
            has_mask,
            pad,
            T == 1 and use_tile.t1,
            v4,
        )
        grid = (32, grid_y, B * Hv)
        tg = (32, max(1, min(use_tile.sgt, grid_y)), 1)
        template = [
            ("InT", in_dtype),
            ("StT", st_dtype),
            ("Dv", Dv),
            ("Hk", Hk),
            ("Hv", Hv),
        ]
        out_dtypes = [in_dtype, st_dtype]

    inputs = [q, k, v, g, beta, state, T]
    if has_mask:
        inputs.append(mask)
    return kernel(
        inputs=inputs,
        template=template,
        grid=grid,
        threadgroup=tg,
        output_shapes=[(B, T, Hv, Dv), state.shape],
        output_dtypes=out_dtypes,
    )


gated_delta = gated_delta_kda


def dispatch_info(
    B: int,
    T: int,
    Hk: int,
    Hv: int,
    Dk: int,
    Dv: int,
    dtype: str = "bfloat16",
    vector_gate: bool = True,
    masked: bool = False,
) -> dict:
    """Return resolved tile and Metal launch geometry for a shape."""
    tile = select_tile(B, T, Hv, Dv, Dk)
    rps = (32 // tile.lpr) * tile.rpl
    grid_y = -(-Dv // rps)
    max_tgy_for_wave = max(1, (grid_y * B * Hv) // 32)
    tg_y = max(1, min(tile.sgt, grid_y, max_tgy_for_wave))
    return {
        "tile": tile,
        "grid": (32, grid_y, B * Hv),
        "threadgroup": (32, tg_y, 1),
        "pad": Dv % rps != 0,
        "decode": T == 1 and tile.t1,
    }


def build_dispatch_msl(
    B: int,
    T: int,
    Hk: int,
    Hv: int,
    Dk: int,
    Dv: int,
    dtype: str = "bfloat16",
    g_dtype: str = "float32",
    state_dtype: str = "float32",
    vector_gate: bool = True,
    masked: bool = False,
) -> tuple[str, str, tuple[int, int, int], tuple[int, int, int]]:
    """Build standalone compilable MSL and launch geometry for Metal PSO introspection."""
    dt_map = {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}
    in_tag = _tag(dt_map.get(dtype, mx.bfloat16)) or "bf16"
    g_tag = _tag(dt_map.get(g_dtype, mx.float32)) or "f32"
    st_tag = _tag(dt_map.get(state_dtype, mx.float32)) or "f32"
    tile = select_tile(B, T, Hv, Dv, Dk)
    rps = (32 // tile.lpr) * tile.rpl
    grid_y = -(-Dv // rps)
    max_tgy_for_wave = max(1, (grid_y * B * Hv) // 32)
    tg_y = max(1, min(tile.sgt, grid_y, max_tgy_for_wave))
    pad = Dv % rps != 0
    v_size = B * T * Hv * Dv
    v4 = tile.vy4 and tile.vload and tile.rpl % 4 == 0 and not pad and v_size >= 8
    body = _source(tile, Dk, in_tag, g_tag, st_tag, vector_gate, masked, pad, T == 1 and tile.t1, v4)

    in_t = _MSL_TYPES[in_tag]
    g_t = _MSL_TYPES[g_tag]
    st_t = _MSL_TYPES[st_tag]
    fn_name = f"kda_gdn_inspect_{in_tag}_k{Dk}_v{Dv}_t{T}"
    mask_param = ",\n  const device bool* mask [[buffer(7)]]" if masked else ""
    out_idx = 8 if masked else 7
    full_msl = f"""#include <metal_stdlib>
using namespace metal;
typedef bfloat bfloat16_t;
using InT = {in_t};
using StT = {st_t};
constant int Dv = {Dv};
constant int Hk = {Hk};
constant int Hv = {Hv};

[[kernel]] void {fn_name}(
  const device InT* q [[buffer(0)]],
  const device InT* k [[buffer(1)]],
  const device InT* v [[buffer(2)]],
  const device {g_t}* g [[buffer(3)]],
  const device InT* beta [[buffer(4)]],
  const device StT* state_in [[buffer(5)]],
  const constant int& T [[buffer(6)]]{mask_param},
  device InT* y [[buffer({out_idx})]],
  device StT* state_out [[buffer({out_idx + 1})]],
  uint3 thread_position_in_grid [[thread_position_in_grid]],
  uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{
{body}
}}
"""
    return fn_name, full_msl, (32, grid_y, B * Hv), (32, tg_y, 1)
