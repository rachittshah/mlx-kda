"""c4_adaptive: the best measured lane layout per HC, with a scalar fallback.

A matrix of HC x HC floats is split over ``L = HC*HC / E`` neighbouring lanes
of one 32-lane simdgroup, ``E`` elements per lane, in row-major order (lane
``p`` of a matrix holds flat elements ``[p*E, (p+1)*E)``). Loads and stores
are float4 and coalesced: lane ``slot`` touches floats ``[slot*E, slot*E+E)``.

* ``E >= HC``: a lane holds ``E/HC`` whole rows. Row sums are local. Column
  sums are a local add over the lane's rows followed by ``log2(L)``
  ``simd_shuffle_xor`` steps on float4 values.
* ``E < HC``: a row is split over ``HC/E`` lanes. Row sums need
  ``log2(HC/E)`` scalar shuffles, column sums ``log2(HC)`` vector shuffles.
* ``E == HC*HC``: one thread per matrix, no shuffles, everything in float4
  registers.

Each sum is followed by one reciprocal and multiplies instead of HC divisions.
No threadgroup memory and no barriers are used. The grid is rounded up so
every simdgroup is full; lanes past the end run the same shuffles on a copy of
matrix 0 and skip the store.

This candidate keeps 16 to 64 floats per lane (4 to 16 float4 registers, the
measured sweet spot): HC=4 runs one thread per matrix, HC=8 uses 2 lanes per
matrix (4 rows each), HC=16 uses 4 lanes per matrix (4 rows each), HC=32 uses
16 lanes per matrix (2 rows each). The reciprocal is
``fast::divide(1.0f, x)``: MLX 0.32.5 compiles kernels in the "safe" math
mode, where ``1.0f / x`` is a full IEEE division and costs up to 2x on the
compute bound shapes. The kernels index the flat buffer, so the wrapper
builds no reshape nodes (about 0.3 us per call at the launch floor).

HC that is not a power of two, or larger than 32, uses the scalar fallback
(one thread per matrix, the upstream layout with static indexing and
reciprocal multiplies).
"""

from __future__ import annotations

from typing import Callable

import mlx.core as mx

NAME = "c4_adaptive"
_PREFIX = "ds41_sinkhorn_c4"

_SIMD = 32  # lanes per simdgroup this module is written for (checked at import)
_TG = 256  # threads per threadgroup for the cooperative layouts

_VT = {1: "float", 2: "float2", 4: "float4"}


# --------------------------------------------------------------------------
# Metal source generators
# --------------------------------------------------------------------------
def _tree_sum(terms: list[str]) -> str:
    """Balanced add tree, so the dependency chain is log2(len) deep."""
    terms = list(terms)
    while len(terms) > 1:
        nxt = [f"({terms[i]} + {terms[i + 1]})" for i in range(0, len(terms) - 1, 2)]
        if len(terms) % 2:
            nxt.append(terms[-1])
        terms = nxt
    return terms[0]


def _hsum(var: str, w: int) -> str:
    if w == 1:
        return var
    if w == 2:
        return f"({var}.x + {var}.y)"
    return f"(({var}.x + {var}.y) + ({var}.z + {var}.w))"


def _masks(lo: int, hi: int) -> list[int]:
    """Powers of two m with lo <= m < hi."""
    out, m = [], lo
    while m < hi:
        out.append(m)
        m *= 2
    return out


_RECIP = {
    "op": "1.0f / ({x})",  # plain operator: IEEE division in the default math mode
    "fast": "fast::divide(1.0f, {x})",
    "precise": "precise::divide(1.0f, {x})",
}


def _coop_source(hc: int, e: int, f32: bool, recip: str = "op", vec_store: bool = True) -> str:
    """Kernel body for HC x HC matrices with ``e`` elements per lane.

    ``f32`` selects packed float4 loads; otherwise elements are read one by
    one and converted to float (fp16 and bf16 inputs). ``recip`` picks how
    the reciprocal is written (see ``_RECIP``). ``vec_store`` False writes
    the output one float at a time (only used to measure the difference).
    """
    rc = _RECIP[recip].format
    hc2 = hc * hc
    lanes = hc2 // e
    w = min(e, 4)
    vt = _VT[w]
    chunks = e // w
    assert hc2 % e == 0 and lanes <= _SIMD and (lanes & (lanes - 1)) == 0

    src: list[str] = []
    if lanes == 1:
        src += [
            "uint slot = thread_position_in_grid.x;",  # the grid is exactly N
            f"uint base = slot * {e}u;",
        ]
    else:
        src += [
            "uint lane = thread_index_in_simdgroup;",
            "uint slot = threadgroup_position_in_grid.x * threads_per_threadgroup.x"
            f" + simdgroup_index_in_threadgroup * {_SIMD}u + lane;",
            # Element count from the full shape, so comb can keep its batch dims.
            "uint total = 1u;",
            "for (int i = 0; i < comb_ndim; i++) { total *= uint(comb_shape[i]); }",
            f"bool live = slot * {e}u < total;",
            # Lanes past the end still take part in every shuffle. They work on
            # a copy of matrix 0 (always in bounds) and never store.
            f"uint base = (live ? slot : (lane & {lanes - 1}u)) * {e}u;",
        ]

    for j in range(chunks):
        off = f"base + {j * w}u"
        if w == 1:
            src.append(f"float v{j} = float(comb[{off}]);")
        elif f32:
            src.append(f"{vt} v{j} = *(const device packed_{vt}*)(comb + {off});")
        else:
            comps = ", ".join(f"float(comb[{off} + {k}u])" for k in range(w))
            src.append(f"{vt} v{j} = {vt}({comps});")
    src.append("float e = float(eps[0]);")

    row: list[str] = []
    col: list[str] = []
    if e >= hc:
        rows_per_lane = e // hc
        q_per_row = hc // 4
        for i in range(rows_per_lane):
            js = [i * q_per_row + q for q in range(q_per_row)]
            row.append(f"{{ float4 t = {_tree_sum([f'v{j}' for j in js])};")
            row.append(f"  float inv = {rc(x=_hsum('t', 4) + ' + e')};")
            row += [f"  v{j} *= inv;" for j in js]
            row.append("}")
        for q in range(q_per_row):
            js = [i * q_per_row + q for i in range(rows_per_lane)]
            col.append(f"{{ float4 c = {_tree_sum([f'v{j}' for j in js])};")
            col += [f"  c += simd_shuffle_xor(c, (ushort){m});" for m in _masks(1, lanes)]
            col.append(f"  c = {rc(x='c + e')};")
            col += [f"  v{j} *= c;" for j in js]
            col.append("}")
    else:
        lanes_per_row = hc // e
        row.append(f"{{ {vt} t = {_tree_sum([f'v{j}' for j in range(chunks)])};")
        row.append(f"  float s = {_hsum('t', w)};")
        row += [f"  s += simd_shuffle_xor(s, (ushort){m});" for m in _masks(1, lanes_per_row)]
        row.append(f"  float inv = {rc(x='s + e')};")
        row += [f"  v{j} *= inv;" for j in range(chunks)]
        row.append("}")
        for j in range(chunks):
            col.append(f"{{ {vt} c = v{j};")
            col += [
                f"  c += simd_shuffle_xor(c, (ushort){m});" for m in _masks(lanes_per_row, lanes)
            ]
            col.append(f"  v{j} *= {rc(x='c + e')};")
            col.append("}")

    src += col
    src.append("for (int it = 1; it < ITERS; it++) {")
    src += ["  " + line for line in row + col]
    src.append("}")

    store: list[str] = []
    for j in range(chunks):
        off = f"base + {j * w}u"
        if w == 1:
            store.append(f"out[{off}] = v{j};")
        elif not vec_store:
            store += [f"out[{off} + {k}u] = v{j}[{k}];" for k in range(w)]
        else:
            store.append(f"*(device packed_{vt}*)(out + {off}) = v{j};")
    if lanes == 1:
        src += store
    else:
        src.append("if (live) {")
        src += ["  " + line for line in store]
        src.append("}")
    return "\n".join("        " + line for line in src) + "\n"


def _scalar_source(vec_io: bool, recip: str = "op") -> str:
    """Any-HC fallback: one thread per matrix, static indexing, reciprocal multiply.

    ``HC`` and ``ITERS`` are template constants. ``vec_io`` needs float32
    input and ``HC*HC`` divisible by 4.
    """
    if vec_io:
        load = """
        for (int k = 0; k < HC * HC; k += 4) {
            float4 v = *(const device packed_float4*)(comb + n * HC * HC + k);
            m[k] = v.x; m[k + 1] = v.y; m[k + 2] = v.z; m[k + 3] = v.w;
        }"""
        store = """
        for (int k = 0; k < HC * HC; k += 4) {
            *(device packed_float4*)(out + n * HC * HC + k) =
                float4(m[k], m[k + 1], m[k + 2], m[k + 3]);
        }"""
    else:
        load = """
        for (int k = 0; k < HC * HC; k++) {
            m[k] = float(comb[n * HC * HC + k]);
        }"""
        store = """
        for (int k = 0; k < HC * HC; k++) {
            out[n * HC * HC + k] = m[k];
        }"""
    inv = _RECIP[recip].format(x="s + e")
    cols = f"""
            for (int c = 0; c < HC; c++) {{
                float s = 0.0f;
                for (int r = 0; r < HC; r++) {{ s += m[r * HC + c]; }}
                float inv = {inv};
                for (int r = 0; r < HC; r++) {{ m[r * HC + c] *= inv; }}
            }}"""
    rows = f"""
            for (int r = 0; r < HC; r++) {{
                float s = 0.0f;
                for (int c = 0; c < HC; c++) {{ s += m[r * HC + c]; }}
                float inv = {inv};
                for (int c = 0; c < HC; c++) {{ m[r * HC + c] *= inv; }}
            }}"""
    return f"""
        uint n = thread_position_in_grid.x;  // the grid is exactly N
        float m[HC * HC];{load}
        float e = float(eps[0]);
        {{{cols}
        }}
        for (int it = 1; it < ITERS; it++) {{{rows}{cols}
        }}{store}
    """


# --------------------------------------------------------------------------
# Python side
# --------------------------------------------------------------------------
def _simd_width() -> int:
    """Lanes per simdgroup on this GPU (0 without Metal). One tiny launch."""
    if not mx.metal.is_available():
        return 0
    probe = mx.fast.metal_kernel(
        name=f"{_PREFIX}_simd_probe",
        input_names=["inp"],
        output_names=["out"],
        source="out[thread_position_in_grid.x] = inp[0] + float(threads_per_simdgroup);",
    )
    try:
        with mx.stream(mx.gpu):
            (o,) = probe(
                inputs=[mx.zeros((1,), dtype=mx.float32)],
                grid=(1, 1, 1),
                threadgroup=(1, 1, 1),
                output_shapes=[(1,)],
                output_dtypes=[mx.float32],
            )
            return int(o.item())
    except Exception:  # no usable GPU: every HC then takes the scalar fallback
        return 0


_METAL = mx.metal.is_available()
_SIMD_OK = _METAL and _simd_width() == _SIMD
_HALF = (mx.float16, mx.bfloat16)


def _mx_fallback(comb: mx.array, iters: int, eps: mx.array) -> mx.array:
    """Upstream's non-Metal loop (CPU device, no Metal, iters < 1 or empty input)."""
    comb = comb.astype(mx.float32)
    comb = comb / (mx.sum(comb, axis=-2, keepdims=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (mx.sum(comb, axis=-1, keepdims=True) + eps)
        comb = comb / (mx.sum(comb, axis=-2, keepdims=True) + eps)
    return comb


def make_sinkhorn(
    prefix: str,
    layout: Callable[[int], int],
    tg: int = _TG,
    math_mode: str | None = None,
    recip: str = "op",
    vec_io: bool = True,
    reshape: bool = False,
) -> Callable[[mx.array, int, mx.array], mx.array]:
    """Build ``sinkhorn(comb, iters, eps)``.

    ``layout(hc)`` returns the elements per lane for HC x HC matrices, or 0
    for the scalar fallback. ``tg`` is the threadgroup size (a multiple of
    32). ``math_mode`` None keeps the MLX default ("safe"). ``recip`` is a
    key of ``_RECIP``. ``vec_io`` False reads and writes one float at a time
    and ``reshape`` True flattens to [N, HC, HC] first as upstream does (both
    for measurement only). The kernels index the flat buffer, so by default
    comb and out keep their batch shape and no reshape node is built.
    """
    assert tg % _SIMD == 0
    opts = {"math_mode": math_mode} if math_mode else None
    cache: dict = {}
    e_by_hc: dict = {}

    def kernel_for(hc: int, e: int, f32: bool):
        key = (hc, e, f32)
        kern = cache.get(key)
        if kern is None:
            tag = "f32" if f32 else "gen"
            if e:
                name = f"{prefix}_hc{hc}_e{e}_{tag}"
                source = _coop_source(hc, e, f32 and vec_io, recip, vec_io)
            else:
                name, source = f"{prefix}_scalar_{tag}", _scalar_source(f32 and vec_io, recip)
            kern = mx.fast.metal_kernel(
                name=name,
                input_names=["comb", "eps"],
                output_names=["out"],
                source=source,
                compile_options=opts,
            )
            cache[key] = kern
        return kern

    def pick(hc: int) -> int:
        """Validated elements per lane for this HC, 0 for the scalar fallback."""
        e = e_by_hc.get(hc)
        if e is None:
            hc2 = hc * hc
            e = 0
            if 4 <= hc <= _SIMD and hc & (hc - 1) == 0:
                e = layout(hc)
                if e <= 0 or e & (e - 1) or e > hc2 or hc2 // e > _SIMD:
                    e = 0  # not a layout that fits in one simdgroup
                elif e != hc2 and not _SIMD_OK:
                    e = 0
            e_by_hc[hc] = e
        return e

    if _METAL:
        for hc in (4, 8, 16, 32):  # build once at import; compiled on first use
            if pick(hc):
                kernel_for(hc, pick(hc), True)
        kernel_for(0, 0, True)
        kernel_for(0, 0, False)

    def sinkhorn(comb: mx.array, iters: int, eps: mx.array) -> mx.array:
        if not _METAL or iters < 1 or comb.size == 0 or mx.default_device() != mx.gpu:
            return _mx_fallback(comb, iters, eps)
        shape = comb.shape
        hc = shape[-1]
        hc2 = hc * hc
        dt = comb.dtype
        f32 = dt == mx.float32
        if not f32 and dt not in _HALF:
            comb = comb.astype(mx.float32)
            f32 = True
        n = comb.size // hc2
        flat = comb.reshape(n, hc, hc) if reshape else comb
        e = pick(hc)
        if e:
            lanes = hc2 // e
            if lanes == 1:
                grid, tgs = n, min(n, tg)
            else:
                total = n * lanes
                tgs = min(tg, (total + _SIMD - 1) // _SIMD * _SIMD)
                grid = (total + tgs - 1) // tgs * tgs
            (out,) = kernel_for(hc, e, f32)(
                inputs=[flat, eps],
                template=[("ITERS", iters)],
                grid=(grid, 1, 1),
                threadgroup=(tgs, 1, 1),
                output_shapes=[flat.shape if reshape else shape],
                output_dtypes=[mx.float32],
            )
        else:
            # MLX binds inputs with fewer than 8 elements in the constant address
            # space, where the device float4 cast does not compile. HC >= 4
            # always has at least 16 elements.
            (out,) = kernel_for(0, 0, f32 and hc2 % 4 == 0 and hc >= 4)(
                inputs=[flat, eps],
                template=[("HC", hc), ("ITERS", iters)],
                grid=(n, 1, 1),
                threadgroup=(min(n, 256), 1, 1),
                output_shapes=[flat.shape if reshape else shape],
                output_dtypes=[mx.float32],
            )
        return out.reshape(shape) if reshape else out

    return sinkhorn


_RECIP_MODE = "fast"  # key of _RECIP


_E = {4: 16, 8: 32, 16: 64, 32: 64}  # elements per lane, from sweep_fable.py


def _layout(hc: int) -> int:
    """Elements per lane for HC x HC matrices (0 = scalar fallback)."""
    return _E.get(hc, 0)


sinkhorn = make_sinkhorn(_PREFIX, _layout, recip=_RECIP_MODE)
