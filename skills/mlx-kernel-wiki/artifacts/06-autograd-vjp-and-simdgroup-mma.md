# Autograd Metal VJPs and ragged simdgroup MMA

Inference-only Metal kernels break the moment someone calls `mx.grad` or `mx.value_and_grad` during fine-tuning, RL rollouts, or diffusion guidance. `mx.fast.metal_kernel` executes as an opaque primitive unless you wrap it in `@mx.custom_function` and register a matching `.vjp` backward kernel.

This page covers two general-purpose patterns backed directly by `mlx-kda init --template`:

1. Differentiable forward + backward Metal kernels verified by **Gate 6 (`vjp_grad`)** (`mlx-kda init --template vjp`).
2. Ragged-safe Apple Silicon `simdgroup_matrix<float, 8, 8>` hardware MMA tiles (`mlx-kda init --template mma`).

## 1. Differentiable Metal kernels (`@mx.custom_function` + `.vjp`)

When you decorate a Python function with `@mx.custom_function`, MLX calls your `.vjp(primals, cotangent, output)` handler during reverse-mode autodiff:

- Single-output forward functions receive `cotangent` as a single `mx.array` and must return a tuple of gradients matching `primals`.
- Multi-output forward functions receive `cotangents` as a tuple of `mx.array` tensors.
- Accumulate derivative math in `float` inside Metal, even when `x` and `cotangent` arrive in `bfloat16` or `float16`, then cast back to `T(...)` on store.
- Use a range-safe sigmoid helper (`1 / (1 + exp(|x|))`) so large negative or `-inf` inputs never produce `0 * inf` NaNs in the backward pass.

```python
import mlx.core as mx
import mlx.nn as nn

HEADER = """
inline float stable_sigmoid(float x) {
    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}
"""

FWD_SRC = """
    uint i = thread_position_in_grid.x;
    float xv = float(x[i]);
    float uv = float(up[i]);
    float sig = stable_sigmoid(xv);
    out[i] = T((xv * sig) * uv);
"""

BWD_SRC = """
    uint i = thread_position_in_grid.x;
    float xv = float(x[i]);
    float uv = float(up[i]);
    float gv = float(cotan[i]);
    float sig = stable_sigmoid(xv);
    float silu = xv * sig;
    float dsilu = sig + silu * (1.0f - sig);
    dx[i] = T(gv * uv * dsilu);
    dup[i] = T(gv * silu);
"""

_fwd = mx.fast.metal_kernel(
    name="swiglu_fwd", input_names=["x", "up"], output_names=["out"], header=HEADER, source=FWD_SRC
)
_bwd = mx.fast.metal_kernel(
    name="swiglu_bwd", input_names=["x", "up", "cotan"], output_names=["dx", "dup"], header=HEADER, source=BWD_SRC
)

@mx.custom_function
def fused_swiglu(x, up):
    tg = min(256, max(1, x.size))
    return _fwd(
        inputs=[x, up],
        template=[("T", x.dtype)],
        grid=(x.size, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]

@fused_swiglu.vjp
def _fused_swiglu_vjp(primals, cotangent, _output):
    x, up = primals
    tg = min(256, max(1, x.size))
    dx, dup = _bwd(
        inputs=[x, up, cotangent],
        template=[("T", x.dtype)],
        grid=(x.size, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape, up.shape],
        output_dtypes=[x.dtype, up.dtype],
    )
    return dx, dup
```

### How Gate 6 (`vjp_grad`) catches broken backward kernels

An agent asked to speed up a training op can pass all five forward gates while shipping a broken `.vjp` (for example, omitting `silu * (1 - sig)` from `d/dx silu(x)` or swapping `dx` and `dup`). Set `supports_grad=True` on `KernelTask` (or pass `mlx-kda verify <task> --check-grad`) to run Gate 6 automatically:

1. **Random-cotangent VJP parity:** `gate_vjp_grad` draws random cotangent tensors across training and holdout workloads and compares `mx.vjp(candidate_fn, ...)` element-by-element against `mx.vjp(reference_fn, ...)` promoted to FP32.
2. **Central finite-difference directional slope check:** On a unit-norm random perturbation direction $d$, Gate 6 evaluates $\frac{\langle f_{\text{ref}}(x + \varepsilon d) - f_{\text{ref}}(x - \varepsilon d), v \rangle}{2\varepsilon}$ in FP32 and compares that numerical slope against $\langle \text{VJP}_{\text{cand}}(x, v), d \rangle$. Even if someone mistakenly reuses a broken custom op inside `reference_fn`, finite differences on forward outputs expose the wrong derivative.

## 2. Ragged-safe 8x8 hardware MMA (`simdgroup_matrix`)

Apple GPUs execute 8x8 matrix-multiply-accumulate tiles cooperatively across all 32 lanes of a simdgroup (`#include <metal_simdgroup_matrix>`). Calling `simdgroup_load` or `simdgroup_store` directly on device pointers fails on holdout shapes whenever `M`, `N`, or `K` is not a multiple of 8.

Stage each 8x8 tile through a zero-padded `threadgroup float` buffer (`As[64]`, `Bs[64]`, `Cs[64]`) with explicit bounds checks on load and store, and never `return` early before `simdgroup_load` or `threadgroup_barrier`:

```cpp
// header: #include <metal_simdgroup_matrix>
uint lane = thread_index_in_simdgroup;
uint tile_n = thread_position_in_grid.x / 32u;
uint tile_m = thread_position_in_grid.y;
uint M = uint(a_shape[0]), K = uint(a_shape[1]), N = uint(b_shape[1]);
uint m0 = tile_m * 8u, n0 = tile_n * 8u;

threadgroup float As[64];
threadgroup float Bs[64];
threadgroup float Cs[64];
simdgroup_float8x8 acc(0.0f);

for (uint k0 = 0u; k0 < K; k0 += 8u) {
    for (uint idx = lane; idx < 64u; idx += 32u) {
        uint r = idx / 8u, c = idx % 8u;
        As[idx] = (m0 + r < M && k0 + c < K) ? float(a[(m0 + r) * K + (k0 + c)]) : 0.0f;
        Bs[idx] = (k0 + r < K && n0 + c < N) ? float(b[(k0 + r) * N + (n0 + c)]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 ma, mb;
    simdgroup_load(ma, As, 8);
    simdgroup_load(mb, Bs, 8);
    simdgroup_multiply_accumulate(acc, ma, mb, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

simdgroup_store(acc, Cs, 8);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint idx = lane; idx < 64u; idx += 32u) {
    uint r = idx / 8u, c = idx % 8u;
    if (m0 + r < M && n0 + c < N) {
        out[(m0 + r) * N + (n0 + c)] = Cs[idx];
    }
}
```

## Scaffold commands

Generate any of the four built-in task archetypes directly from the CLI:

```bash
mlx-kda init my_elem --template elementwise
mlx-kda init my_norm --template reduction
mlx-kda init my_grad --template vjp
mlx-kda init my_gemm --template mma
```
