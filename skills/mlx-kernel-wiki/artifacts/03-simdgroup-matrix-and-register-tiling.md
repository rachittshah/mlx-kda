# Simdgroup matrix and register tiling

Apple GPUs from M1 onward expose a cooperative 8x8 matrix type, `simdgroup_matrix<T, 8, 8>`. The 32 lanes of a simdgroup jointly hold one 8x8 tile, and `simdgroup_multiply_accumulate` computes `D = A * B + C` on three tiles. It is the Metal counterpart of a CUDA `wmma` fragment at a fixed 8x8x8 shape. MLX's own `steel` GEMM kernels are built from it.

The second half of this page covers register tiling for recurrences, where each thread keeps a slice of a state matrix in registers across many time steps.

All code ran on an M4 Max with MLX 0.32.5 and was checked against `a @ b` or a pure MLX loop.

## Includes and types

`mx.fast.metal_kernel` bodies can use `simdgroup_matrix`, `simdgroup_load`, `simdgroup_store` and `simdgroup_multiply_accumulate` with no extra `#include`: every kernel on this page compiled without one, because the headers MLX prepends already declare them. A `bfloat` tile kernel with `#include <metal_simdgroup_matrix>` in `header=` also compiled and matched, so the include is safe to add if you prefer to be explicit.

Tiles of `float`, `half` and `bfloat` all compiled and matched `a @ b` on this M4 Max. Check `bfloat` tiles on M1 and M2 before you rely on them there. Mixed precision works: load `simdgroup_matrix<half, 8, 8>` tiles and accumulate into `simdgroup_matrix<float, 8, 8>`.

| Call | Meaning |
|---|---|
| `simdgroup_matrix<float, 8, 8> c(0.0f);` | zero tile. The one-argument constructor sets the diagonal, so `c(2.0f)` is `2 * I` |
| `make_filled_simdgroup_matrix<float, 8, 8>(v)` | every element set to `v` |
| `simdgroup_load(m, ptr, stride)` | load 8x8 starting at `ptr`, row `r` begins at `ptr + r * stride` |
| `simdgroup_load(m, ptr, stride, ulong2(0, 0), true)` | same, transposed on load |
| `simdgroup_multiply_accumulate(d, a, b, c)` | `d = a * b + c` |
| `simdgroup_store(m, ptr, stride)` | write 8x8 back with the same stride rule |

All 32 lanes of the simdgroup must call these together. `stride` is in elements.

## One 8x8 tile with a transposed load

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

src = """
simdgroup_matrix<half, 8, 8> a, b;
simdgroup_matrix<float, 8, 8> c(0.0f);
simdgroup_load(a, A, 8);
simdgroup_load(b, B, 8, ulong2(0, 0), true);   // B is read as B^T
simdgroup_multiply_accumulate(c, a, b, c);
simdgroup_store(c, C, 8);
simdgroup_store(simdgroup_matrix<float, 8, 8>(2.0f), D, 8);          // 2 * identity
simdgroup_store(make_filled_simdgroup_matrix<float, 8, 8>(2.0f), F, 8); // all 2
"""
k = mx.fast.metal_kernel(name="mma_8x8", input_names=["A", "B"], output_names=["C", "D", "F"],
                         source=src)
with gpu_benchmark_lock():
    A = mx.random.normal((8, 8)).astype(mx.float16)
    B = mx.random.normal((8, 8)).astype(mx.float16)
    C, D, F = k(inputs=[A, B], grid=(32, 1, 1), threadgroup=(32, 1, 1),
                output_shapes=[(8, 8)] * 3, output_dtypes=[mx.float32] * 3)
    ref = A.astype(mx.float32) @ B.astype(mx.float32).T
    assert mx.allclose(C, ref, atol=1e-2)
    assert mx.array_equal(D, 2 * mx.eye(8)) and mx.array_equal(F, mx.full((8, 8), 2.0))
```

## A tiled matmul

Layout of the kernel below:

- One threadgroup computes a 32x32 tile of `C`. It has 4 simdgroups (128 threads) in a 2x2 arrangement.
- Each simdgroup owns a 16x16 block of `C` as a 2x2 array of 8x8 accumulators. These four `simdgroup_matrix<float, 8, 8>` values live in registers for the whole K loop. That is the register tile.
- Each K step of 8 loads two `A` tiles and two `B` tiles and issues four multiply-accumulates. Every loaded tile is used twice.
- `grid` counts threads: `(N / 32) * 128` in x and `M / 32` in y. `threadgroup_position_in_grid.x` picks the column tile and `.y` the row tile.

The kernel requires `M` and `N` to be multiples of 32 and `K` a multiple of 8. The wrapper checks that on the host and raises. Pad the inputs or add an edge path before you use it on other shapes; never let a partial tile read past the buffer.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

src = """
uint sg = simdgroup_index_in_threadgroup;
uint row0 = threadgroup_position_in_grid.y * 32 + (sg / 2) * 16;
uint col0 = threadgroup_position_in_grid.x * 32 + (sg % 2) * 16;

simdgroup_matrix<float, 8, 8> acc[2][2];
for (int i = 0; i < 2; ++i)
  for (int j = 0; j < 2; ++j)
    acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

for (int k = 0; k < K; k += 8) {
  simdgroup_matrix<T, 8, 8> a[2], b[2];
  for (int i = 0; i < 2; ++i) simdgroup_load(a[i], A + (row0 + 8 * i) * K + k, K);
  for (int j = 0; j < 2; ++j) simdgroup_load(b[j], B + k * N + col0 + 8 * j, N);
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j)
      simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
}
for (int i = 0; i < 2; ++i)
  for (int j = 0; j < 2; ++j)
    simdgroup_store(acc[i][j], C + (row0 + 8 * i) * N + col0 + 8 * j, N);
"""
_matmul = mx.fast.metal_kernel(name="sg_matmul_32x32", input_names=["A", "B"],
                               output_names=["C"], source=src)

def matmul(a, b):
    (M, K), (K2, N) = a.shape, b.shape
    if K != K2 or M % 32 or N % 32 or K % 8:
        raise ValueError(f"unsupported shape {a.shape} @ {b.shape}")
    return _matmul(inputs=[a, b], template=[("T", a.dtype), ("M", M), ("N", N), ("K", K)],
                   grid=((N // 32) * 128, M // 32, 1), threadgroup=(128, 1, 1),
                   output_shapes=[(M, N)], output_dtypes=[mx.float32])[0]

with gpu_benchmark_lock():
    for dt, tol in ((mx.float32, 1e-3), (mx.float16, 5e-2)):
        for M, N, K in ((32, 32, 8), (64, 96, 40), (256, 128, 512)):
            a = mx.random.normal((M, K)).astype(dt)
            b = mx.random.normal((K, N)).astype(dt)
            ref = a.astype(mx.float32) @ b.astype(mx.float32)
            assert mx.allclose(matmul(a, b), ref, atol=tol, rtol=tol), (dt, M, N, K)
    try:
        matmul(mx.zeros((33, 32)), mx.zeros((32, 32)))
        raise AssertionError("edge shape should be rejected")
    except ValueError:
        pass
```

This kernel loads straight from device memory. The next steps toward MLX `steel` performance are staging `A` and `B` tiles in `threadgroup` memory (one load shared by all four simdgroups), double buffering those tiles, and a larger register tile per simdgroup. Watch the pipeline's `maxTotalThreadsPerThreadgroup` as you grow the register tile: more accumulators per thread raise register use and can cap the threadgroup size. Check it with `introspect_pipeline` on each chip. For production GEMMs, call `mx.matmul`; write your own only when you fuse something into it.

## Register-resident state for linear attention

Linear attention and the gated delta rule run a recurrence over time with a state matrix `S` of shape `[Dk, Dv]` per batch and head. The simple gated form is:

```text
S_t = g_t * S_{t-1} + k_t^T v_t        (outer product, [Dk, Dv])
o_t = q_t S_t                          ([Dv])
```

Reading and writing `S` through device memory at every step makes the kernel bandwidth bound on traffic that never needed to leave the core. Instead, keep `S` in registers for the whole sequence:

- One simdgroup owns `DV_PER` columns of `S`. Lane `l` holds rows `l, l + 32, l + 64, ...`, so each lane keeps `(DK / 32) * DV_PER` floats in a private array.
- At each step a lane loads its `DK / 32` entries of `q_t` and `k_t` once and reuses them across all `DV_PER` columns. Larger `DV_PER` means fewer reloads of `q` and `k` per output column, and more registers per thread.
- `o_t[c] = sum_i q_t[i] * S[i, c]` is a partial dot product per lane followed by `simd_sum`.
- `S` is written to memory once, at the end.

The column guard `if (col0 >= Dv) return;` is safe here because all 32 lanes of a simdgroup share the same `col0`, and the kernel has no barriers.

```python
import mlx.core as mx
from mlx_kda.lock import gpu_benchmark_lock

src = """
uint lane = thread_index_in_simdgroup;
uint col0 = thread_position_in_grid.y * DV_PER;
uint b = thread_position_in_grid.z;
if (col0 >= uint(Dv)) return;                 // uniform per simdgroup
constexpr int R = DK / 32;                    // rows of S per lane

float S[R][DV_PER];
for (int r = 0; r < R; ++r)
  for (int c = 0; c < DV_PER; ++c) S[r][c] = 0.0f;

for (int t = 0; t < Tlen; ++t) {
  size_t qk_off = (size_t(b) * Tlen + t) * DK;
  size_t v_off = (size_t(b) * Tlen + t) * Dv + col0;
  float gt = float(g[size_t(b) * Tlen + t]);
  float kr[R], qr[R];
  for (int r = 0; r < R; ++r) {
    kr[r] = float(k[qk_off + lane + 32 * r]);
    qr[r] = float(q[qk_off + lane + 32 * r]);
  }
  for (int c = 0; c < DV_PER; ++c) {
    float vc = float(v[v_off + c]);
    float acc = 0.0f;
    for (int r = 0; r < R; ++r) {
      S[r][c] = gt * S[r][c] + kr[r] * vc;
      acc += qr[r] * S[r][c];
    }
    acc = simd_sum(acc);
    if (lane == 0) o[v_off + c] = T(acc);
  }
}
for (int r = 0; r < R; ++r)
  for (int c = 0; c < DV_PER; ++c)
    S_out[(size_t(b) * DK + lane + 32 * r) * Dv + col0 + c] = S[r][c];
"""
_recurrent = mx.fast.metal_kernel(name="gated_linear_attn_recurrent",
                                  input_names=["q", "k", "v", "g", "Tlen", "Dv"],
                                  output_names=["o", "S_out"], source=src)

def gated_linear_attention(q, k, v, g, dv_per=4):
    B, T, DK = q.shape
    Dv = v.shape[-1]
    assert DK % 32 == 0 and Dv % dv_per == 0
    return _recurrent(inputs=[q, k, v, g, T, Dv],
                      template=[("T", q.dtype), ("DK", DK), ("DV_PER", dv_per)],
                      grid=(32, Dv // dv_per, B), threadgroup=(32, 4, 1),
                      output_shapes=[(B, T, Dv), (B, DK, Dv)],
                      output_dtypes=[q.dtype, mx.float32])

def reference(q, k, v, g):
    q, k, v, g = (a.astype(mx.float32) for a in (q, k, v, g))
    B, T, DK = q.shape
    S = mx.zeros((B, DK, v.shape[-1]))
    outs = []
    for t in range(T):
        S = g[:, t, None, None] * S + k[:, t, :, None] * v[:, t, None, :]
        outs.append((q[:, t, :, None] * S).sum(axis=1))
    return mx.stack(outs, axis=1), S

with gpu_benchmark_lock():
    for dt, tol in ((mx.float32, 1e-4), (mx.float16, 2e-2)):
        for B, T, DK, Dv, dv_per in ((1, 5, 32, 8, 1), (2, 33, 64, 128, 4), (3, 16, 128, 64, 8)):
            q = (mx.random.normal((B, T, DK)) / DK ** 0.5).astype(dt)
            k = (mx.random.normal((B, T, DK)) / DK ** 0.5).astype(dt)
            v = mx.random.normal((B, T, Dv)).astype(dt)
            g = mx.random.uniform(0.8, 1.0, (B, T)).astype(dt)
            o, S = gated_linear_attention(q, k, v, g, dv_per)
            o_ref, S_ref = reference(q, k, v, g)
            assert mx.allclose(o.astype(mx.float32), o_ref, atol=tol, rtol=tol), (dt, B, T, DK, Dv)
            assert mx.allclose(S, S_ref, atol=tol, rtol=tol)
```

## Extending the recurrence

The same layout carries over to the gated delta rule used in `Qwen3.5-2B/4B/9B`, `kev-9b` and `Kimi-Linear`. `mlx-lm` 0.32.2 (`mlx_lm/models/gated_delta.py`) keeps one `[Dv, Dk]` state row per simdgroup with `Dk / 32` floats per lane, and runs this order per step:

```text
S     = g_t * S
m     = k_t S                           (one dot product per column)
S     = S + k_t^T (beta_t * (v_t - m))
o_t   = q_t S
```

In the upstream kernel, the decay and the partial `k S` sum happen in one loop, then `simd_sum` finishes `m`, then a second loop applies the update and accumulates `q S` for the output. In this page's layout, the extra term is `m[c] = simd_sum(sum_r kr[r] * S[r][c])`, computed after the decay and before the update. The state stays in registers and the per-step cost grows by one reduction per column.

Tuning notes for this pattern:

- `DV_PER` trades `q`/`k` reuse against registers. With `DK = 128` and `DV_PER = 8`, each lane holds 32 floats of state plus 8 for `q` and `k`. Measure `maxTotalThreadsPerThreadgroup` and DRAM-cold latency for `DV_PER` in {1, 2, 4, 8} on each chip. Expect the best value to move between M1/M2 and the Dynamic Caching GPUs (M3 and later), since register allocation works differently; this page did not measure it.
- The grid is `B * Dv / DV_PER` simdgroups. For decode with `B = 1` and `Dv = 128`, `DV_PER = 8` launches only 16 simdgroups on a GPU with 32 or 40 cores, which leaves most cores idle (`UNDER_OCCUPIED_GRID`). Add heads to the grid, or lower `DV_PER` for small batches.
- Sequence length is a runtime scalar (`Tlen`). Making it a template recompiles the kernel for every prompt length.
