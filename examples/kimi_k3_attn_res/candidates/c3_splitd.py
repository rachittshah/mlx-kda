"""c3_splitd: split-D across many threadgroups, two dispatches.

Upstream runs one threadgroup per token, so at N = 1 only one GPU core works.
Here D is cut into G chunks of CE elements and every (chunk, token) pair gets
its own small threadgroup:

1. ``partials``: each threadgroup computes the K + 2 partial sums (K dot
   products with w_eff, partial . w_eff, partial . partial) over its chunk and
   writes them to a float32 scratch of shape [N, G, K + 2].
2. ``finish``: each threadgroup reduces the G partial sums of its token (lanes
   split over G, then simd_sum, no barrier), recomputes the softmax
   redundantly and writes its own output chunk, re-reading its raw chunk
   (which is still in cache from step 1).

Loads are 16 bytes wide when D and the pointers allow it, scalar otherwise.
"""

from __future__ import annotations

import mlx.core as mx

NAME = "c3_splitd"

HEADER = r"""
#pragma clang diagnostic ignored "-Wc++17-extensions"
#define UNROLL _Pragma("clang loop unroll(full)")

// Element type per DT: 0 = float32, 1 = float16, 2 = bfloat16.
template <int DT> struct ET;
template <> struct ET<0> { typedef float T; };
template <> struct ET<1> { typedef half T; };
template <> struct ET<2> { typedef bfloat T; };

// V elements as one typed vector; V == 8 (16 bytes of 16-bit data) is a pair.
// Typed vector loads matter: reading the same bytes through a reinterpreted
// ushort / uint4 pointer and unpacking bits measured several times slower.
template <typename E> struct Pair8 { vec<E, 4> a; vec<E, 4> b; };
template <typename E, int V> struct VecT { typedef vec<E, V> T; };
template <typename E> struct VecT<E, 1> { typedef E T; };
template <typename E> struct VecT<E, 8> { typedef Pair8<E> T; };

template <int DT, int V> struct Vec {
  typedef typename ET<DT>::T E;
  typedef typename VecT<E, V>::T S;
  static inline void unpack(S r, thread float* f) {
    if constexpr (V == 1) {
      f[0] = float(r);
    } else if constexpr (V == 8) {
      float4 x = float4(r.a);
      float4 y = float4(r.b);
      UNROLL for (int e = 0; e < 4; ++e) {
        f[e] = x[e];
        f[4 + e] = y[e];
      }
    } else {
      vec<float, V> x = vec<float, V>(r);
      UNROLL for (int e = 0; e < V; ++e) f[e] = x[e];
    }
  }
  static inline S pack(thread const float* f) {
    S r;
    if constexpr (V == 1) {
      r = E(f[0]);
    } else if constexpr (V == 8) {
      r.a = vec<E, 4>(float4(f[0], f[1], f[2], f[3]));
      r.b = vec<E, 4>(float4(f[4], f[5], f[6], f[7]));
    } else {
      vec<float, V> x;
      UNROLL for (int e = 0; e < V; ++e) x[e] = f[e];
      r = S(x);
    }
    return r;
  }
};

// Reinterpret a buffer pointer as vectors of the same element type. MLX passes
// tiny inputs in the constant address space, so overload on both.
template <typename S, typename T> inline const device S* rc(const device T* p) {
  return reinterpret_cast<const device S*>(p);
}
template <typename S, typename T> inline const constant S* rc(const constant T* p) {
  return reinterpret_cast<const constant S*>(p);
}
template <typename S, typename T> inline device S* rcw(device T* p) {
  return reinterpret_cast<device S*>(p);
}
template <typename P> inline ulong addr(P p) { return reinterpret_cast<ulong>(p); }

// Wide loads need every row start aligned to the vector size. Rows are aligned
// when D % V == 0 (chosen on the host) and the base pointers are aligned, which
// is checked here at run time (row-contiguous views can carry an odd offset).
template <int DT, int V, typename PR, typename PP, typename PW, typename PO>
inline bool vec_ok(PR raw, PP partial, PW w_eff, PO out) {
  constexpr ulong m = ulong(V * ((DT == 0) ? 4 : 2)) - 1;
  constexpr ulong mw = ulong((V < 4 ? V : 4) * 4) - 1;
  return ((addr(raw) | addr(partial) | addr(out)) & m) == 0 && (addr(w_eff) & mw) == 0;
}

// Load V float32 weights at vector index j (V == 8 is two 16-byte loads).
template <int V, typename PW> inline void load_w(PW w_eff, uint j, thread float* w) {
  constexpr int WV = V < 4 ? V : 4;
  typedef Vec<0, WV> VW;
  auto wp = rc<typename VW::S>(w_eff) + j * (V / WV);
  UNROLL for (int c = 0; c < V / WV; ++c) {
    VW::unpack(wp[c], w + c * WV);
  }
}

// Sum the NACC partials of one token over the G chunks; every simdgroup does it.
template <int NACC, int G, typename PS>
inline void reduce_scratch(PS scratch, uint n, uint lane, thread float* tot) {
  auto s = scratch + n * (G * NACC);
  UNROLL for (int i = 0; i < NACC; ++i) {
    float v = 0.0f;
    for (uint g = lane; g < uint(G); g += 32) v += s[g * NACC + i];
    tot[i] = simd_sum(v);
  }
}

template <int DT, int K, int D, int V, int T, int CE, int G, typename PR, typename PP,
          typename PW>
inline void partials_body(PR raw, PP partial, PW w_eff, device float* scratch, uint NN,
                          uint n, uint g, uint tid, uint lane, uint sg,
                          threadgroup float* shm) {
  constexpr int NACC = K + 2;
  constexpr int NSIMD = T / 32;
  constexpr int DV = D / V;
  constexpr int CV = CE / V;  // vectors per chunk
  typedef Vec<DT, V> VR;
  typedef typename VR::S S;
  auto rawv = rc<S>(raw);
  auto parv = rc<S>(partial) + n * DV;

  float acc[NACC];
  UNROLL for (int i = 0; i < NACC; ++i) acc[i] = 0.0f;
  const uint j0 = g * CV;
  const uint j1 = metal::min(uint(DV), j0 + CV);
  for (uint j = j0 + tid; j < j1; j += T) {
    float w[V], p[V];
    load_w<V>(w_eff, j, w);
    VR::unpack(parv[j], p);
    UNROLL for (int e = 0; e < V; ++e) {
      acc[K] += p[e] * w[e];
      acc[K + 1] += p[e] * p[e];
    }
    UNROLL for (int k = 0; k < K; ++k) {
      float r[V];
      VR::unpack(rawv[(k * NN + n) * DV + j], r);
      UNROLL for (int e = 0; e < V; ++e) acc[k] += r[e] * w[e];
    }
  }
  auto dst = scratch + (n * G + g) * NACC;
  if constexpr (NSIMD == 1) {
    UNROLL for (int i = 0; i < NACC; ++i) {
      float s = simd_sum(acc[i]);
      if (lane == 0) dst[i] = s;
    }
  } else {
    UNROLL for (int i = 0; i < NACC; ++i) {
      float s = simd_sum(acc[i]);
      if (lane == 0) shm[i * NSIMD + sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      UNROLL for (int i = 0; i < NACC; ++i) {
        float s = simd_sum(lane < uint(NSIMD) ? shm[i * NSIMD + lane] : 0.0f);
        if (lane == 0) dst[i] = s;
      }
    }
  }
}

template <int DT, int K, int D, int V, int T, int CE, int G, typename PR, typename PI,
          typename PP, typename PS, typename PE, typename PO>
inline void finish_body(PR raw, PI inv_rms, PP partial, PS scratch,
                        PE eps, PO out, uint NN, uint n, uint g, uint tid, uint lane) {
  constexpr int NACC = K + 2;
  constexpr int DV = D / V;
  constexpr int CV = CE / V;
  typedef Vec<DT, V> VR;
  typedef typename VR::S S;

  float tot[NACC];
  reduce_scratch<NACC, G>(scratch, n, lane, tot);
  float wt[K + 1];
  float rinv = metal::rsqrt(tot[K + 1] / D + eps[0]);
  float m = -1e30f;
  UNROLL for (int k = 0; k < K; ++k) {
    wt[k] = tot[k] * inv_rms[k * NN + n];
    m = metal::max(m, wt[k]);
  }
  wt[K] = tot[K] * rinv;
  m = metal::max(m, wt[K]);
  float den = 0.0f;
  UNROLL for (int k = 0; k <= K; ++k) {
    wt[k] = metal::exp(wt[k] - m);
    den += wt[k];
  }
  float rden = 1.0f / den;
  UNROLL for (int k = 0; k <= K; ++k) wt[k] *= rden;

  auto rawv = rc<S>(raw);
  auto parv = rc<S>(partial) + n * DV;
  auto outv = rcw<S>(out) + n * DV;
  const uint j0 = g * CV;
  const uint j1 = metal::min(uint(DV), j0 + CV);
  for (uint j = j0 + tid; j < j1; j += T) {
    float o[V];
    VR::unpack(parv[j], o);
    UNROLL for (int e = 0; e < V; ++e) o[e] *= wt[K];
    UNROLL for (int k = 0; k < K; ++k) {
      float r[V];
      VR::unpack(rawv[(k * NN + n) * DV + j], r);
      UNROLL for (int e = 0; e < V; ++e) o[e] += wt[k] * r[e];
    }
    outv[j] = VR::pack(o);
  }
}
"""

PARTIALS_SOURCE = r"""
  const uint g = threadgroup_position_in_grid.x;
  const uint n = threadgroup_position_in_grid.y;
  const uint tid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  threadgroup float shm[(K + 2) * (T / 32)];
  if (V == 1 || vec_ok<DT, V>(raw, partial, w_eff, scratch)) {
    partials_body<DT, K, D, V, T, CE, G>(raw, partial, w_eff, scratch, uint(N), n, g, tid, lane, sg, shm);
  } else {
    partials_body<DT, K, D, 1, T, CE, G>(raw, partial, w_eff, scratch, uint(N), n, g, tid, lane, sg, shm);
  }
"""

FINISH_SOURCE = r"""
  const uint g = threadgroup_position_in_grid.x;
  const uint n = threadgroup_position_in_grid.y;
  const uint tid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  if (V == 1 || vec_ok<DT, V>(raw, partial, scratch, out)) {
    finish_body<DT, K, D, V, T, CE, G>(raw, inv_rms, partial, scratch, eps, out, uint(N), n, g, tid, lane);
  } else {
    finish_body<DT, K, D, 1, T, CE, G>(raw, inv_rms, partial, scratch, eps, out, uint(N), n, g, tid, lane);
  }
"""

_DT = {mx.float32: 0, mx.float16: 1, mx.bfloat16: 2}
_VEC_BYTES = 16
_T = 64        # threads per chunk threadgroup
_VPT = 1       # vectors per thread per chunk

_partials = mx.fast.metal_kernel(
    name="c3_partials",
    input_names=["raw", "partial", "w_eff", "N"],
    output_names=["scratch"],
    header=HEADER,
    source=PARTIALS_SOURCE,
)
_finish = mx.fast.metal_kernel(
    name="c3_finish",
    input_names=["raw", "inv_rms", "partial", "scratch", "eps", "N"],
    output_names=["out"],
    header=HEADER,
    source=FINISH_SOURCE,
)

_eps_cache: dict = {}
_cfg_cache: dict = {}


def vec_width(D: int, itemsize: int) -> int:
    v = max(1, _VEC_BYTES // itemsize)
    while v > 1 and D % v:
        v //= 2
    return v


def config(K: int, D: int, itemsize: int, threads: int = _T, vpt: int = _VPT):
    V = vec_width(D, itemsize)
    CE = threads * vpt * V  # elements per chunk (a multiple of V)
    G = -(-D // CE)
    return V, CE, G


def combine(raw, inv_rms, partial_sum, w_eff, eps):
    K, D = raw.shape[0], raw.shape[-1]
    N = raw.size // (K * D)
    dt = partial_sum.dtype
    key = (dt, K, D)
    cfg = _cfg_cache.get(key)
    if cfg is None:
        V, CE, G = config(K, D, dt.size)
        tmpl = [("DT", _DT[dt]), ("K", K), ("D", D), ("V", V), ("T", _T), ("CE", CE), ("G", G)]
        cfg = _cfg_cache.setdefault(key, (tmpl, G))
    tmpl, G = cfg
    eps_arr = _eps_cache.get(eps)
    if eps_arr is None:
        eps_arr = _eps_cache.setdefault(eps, mx.array([eps], dtype=mx.float32))
    scratch = _partials(
        inputs=[raw, partial_sum, w_eff, N],
        template=tmpl,
        grid=(G * _T, N, 1),
        threadgroup=(_T, 1, 1),
        output_shapes=[(N * G * (K + 2),)],
        output_dtypes=[mx.float32],
    )[0]
    return _finish(
        inputs=[raw, inv_rms, partial_sum, scratch, eps_arr, N],
        template=tmpl,
        grid=(G * _T, N, 1),
        threadgroup=(_T, 1, 1),
        output_shapes=[partial_sum.shape],
        output_dtypes=[dt],
    )[0]
