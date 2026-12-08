"""c1_vec_twopass: upstream two-pass structure with wide vector loads and stores.

Same algorithm as the upstream kernel (one 512-thread threadgroup per token,
read raw for the dot products, softmax on thread 0, read raw again for the
output). The only change is the memory access width: raw, partial and out
are accessed as typed vectors (two bfloat4/half4 = 16 bytes, or float4)
instead of scalar 2-byte loads, and w_eff as float4. The vector width V is the largest
power of two with V * itemsize <= 16 bytes that divides D, so every row stays
aligned for any D (D % 8 == 4 uses 8-byte loads, odd D falls back to scalars).

This isolates the effect of vectorization from register caching.
"""

from __future__ import annotations

import mlx.core as mx

NAME = "c1_vec_twopass"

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

template <int DT, int K, int D, int V, int T, typename PR, typename PI, typename PP,
          typename PW, typename PE, typename PO>
inline void c1_body(PR raw, PI inv_rms, PP partial, PW w_eff, PE eps, PO out,
                    uint NN, uint n, uint tid, uint lane, uint sg,
                    threadgroup float* shm, threadgroup float* weights) {

  constexpr int NACC = K + 2;
  constexpr int NSIMD = T / 32;
  constexpr int DV = D / V;
  typedef Vec<DT, V> VR;
  typedef typename VR::S S;

  auto rawv = rc<S>(raw);
  auto parv = rc<S>(partial) + n * DV;
  auto outv = rcw<S>(out) + n * DV;

  float acc[NACC];
  UNROLL for (int i = 0; i < NACC; ++i) acc[i] = 0.0f;

  for (uint j = tid; j < uint(DV); j += T) {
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

  // Same reduction and softmax as upstream (thread 0 does the serial part).
  UNROLL for (int i = 0; i < NACC; ++i) {
    float s = simd_sum(acc[i]);
    if (lane == 0) shm[i * NSIMD + sg] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0) {
    float tot[NACC];
    for (int i = 0; i < NACC; ++i) {
      tot[i] = 0.0f;
      for (int j = 0; j < NSIMD; ++j) tot[i] += shm[i * NSIMD + j];
    }
    float rinv = metal::rsqrt(tot[K + 1] / D + eps[0]);
    float logits[K + 1];
    float m = -1e30f;
    for (int k = 0; k < K; ++k) {
      logits[k] = tot[k] * inv_rms[k * NN + n];
      m = metal::max(m, logits[k]);
    }
    logits[K] = tot[K] * rinv;
    m = metal::max(m, logits[K]);
    float den = 0.0f;
    for (int k = 0; k <= K; ++k) {
      logits[k] = metal::exp(logits[k] - m);
      den += logits[k];
    }
    for (int k = 0; k <= K; ++k) weights[k] = logits[k] / den;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float wt[K + 1];
  UNROLL for (int k = 0; k <= K; ++k) wt[k] = weights[k];

  for (uint j = tid; j < uint(DV); j += T) {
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

SOURCE = r"""
  const uint n = threadgroup_position_in_grid.y;
  const uint tid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  threadgroup float shm[(K + 2) * (T / 32)];
  threadgroup float weights[K + 1];
  if (V > 1 && vec_ok<DT, V>(raw, partial, w_eff, out)) {
    c1_body<DT, K, D, V, T>(raw, inv_rms, partial, w_eff, eps, out, uint(N), n, tid, lane, sg, shm, weights);
  } else {
    c1_body<DT, K, D, 1, T>(raw, inv_rms, partial, w_eff, eps, out, uint(N), n, tid, lane, sg, shm, weights);
  }
"""

_DT = {mx.float32: 0, mx.float16: 1, mx.bfloat16: 2}
_VEC_BYTES = 16  # widest load per thread
_THREADS = 512

_kernel = mx.fast.metal_kernel(
    name="c1_vec_twopass",
    input_names=["raw", "inv_rms", "partial", "w_eff", "eps", "N"],
    output_names=["out"],
    header=HEADER,
    source=SOURCE,
)

_eps_cache: dict = {}
_tmpl_cache: dict = {}


def vec_width(D: int, itemsize: int) -> int:
    v = max(1, _VEC_BYTES // itemsize)
    while v > 1 and D % v:
        v //= 2
    return v


def combine(raw, inv_rms, partial_sum, w_eff, eps):
    K, D = raw.shape[0], raw.shape[-1]
    N = raw.size // (K * D)
    dt = partial_sum.dtype
    key = (dt, K, D)
    tmpl = _tmpl_cache.get(key)
    if tmpl is None:
        V = vec_width(D, dt.size)
        tmpl = _tmpl_cache.setdefault(
            key, [("DT", _DT[dt]), ("K", K), ("D", D), ("V", V), ("T", _THREADS)]
        )
    eps_arr = _eps_cache.get(eps)
    if eps_arr is None:
        eps_arr = _eps_cache.setdefault(eps, mx.array([eps], dtype=mx.float32))
    return _kernel(
        inputs=[raw, inv_rms, partial_sum, w_eff, eps_arr, N],
        template=tmpl,
        grid=(_THREADS, N, 1),
        threadgroup=(_THREADS, 1, 1),
        output_shapes=[partial_sum.shape],
        output_dtypes=[dt],
    )[0]
