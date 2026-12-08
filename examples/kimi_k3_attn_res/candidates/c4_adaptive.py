"""c4_adaptive: the combination we would ship.

Metal side (same source as c2_regcache):
* one threadgroup per token, T = D / V / M rounded up to a simdgroup (<= 1024),
  so each thread owns M = ceil(D / V / 1024) vectors per row;
* typed 16-byte loads and stores (two bfloat4 / half4, or float4), narrower
  when D is not a multiple of 8 and scalar when a view is misaligned;
* raw cached in registers (input type) when K * M * 16 B <= 128 B per thread,
  which covers K <= 8 at D <= 8192 for 16-bit types; otherwise raw is read
  twice like upstream, the second read served from cache;
* simd_sum reduction with one barrier, softmax computed by every thread.

Host side, chosen by N:
* N <= 8 (decode): the call is wrapped in mx.compile so repeated decode calls
  replay the traced graph. In this harness decode sits at a ~6 us host-side
  per-call floor for every kernel, and this is the only change that moved it.
  Decode shapes repeat, so the per-shape compile cache stays small.
* N > 8 (prefill): plain eager call, so a new prompt length never triggers a
  retrace.
Split-D over many threadgroups (c3) is not used: its second launch doubles
the per-call floor and the GPU work at decode is too small to win it back.
"""

from __future__ import annotations

import mlx.core as mx

NAME = "c4_adaptive"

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

// Threadgroup reduction of NACC partial sums, then softmax over K + 1 logits.
// Every thread ends with all K + 1 weights in registers.
template <int K, int D, int T, typename PI, typename PE>
inline void tg_softmax(thread float* acc, PI inv_rms, PE eps, uint NN, uint n,
                       uint lane, uint sg, threadgroup float* shm, thread float* wt) {
  constexpr int NACC = K + 2;
  constexpr int NSIMD = T / 32;
  float tot[NACC];
  if constexpr (NSIMD == 1) {
    UNROLL for (int i = 0; i < NACC; ++i) tot[i] = simd_sum(acc[i]);
  } else {
    UNROLL for (int i = 0; i < NACC; ++i) {
      float s = simd_sum(acc[i]);
      if (lane == 0) shm[i * NSIMD + sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL for (int i = 0; i < NACC; ++i) {
      tot[i] = simd_sum(lane < uint(NSIMD) ? shm[i * NSIMD + lane] : 0.0f);
    }
  }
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
}

template <int DT, int K, int D, int V, int T, int M, bool CACHE, typename PR, typename PI,
          typename PP, typename PW, typename PE, typename PO>
inline void c2_body(PR raw, PI inv_rms, PP partial, PW w_eff, PE eps, PO out,
                    uint NN, uint n, uint tid, uint lane, uint sg, threadgroup float* shm) {
  constexpr int NACC = K + 2;
  constexpr int DV = D / V;
  constexpr bool FULL = (M * T == DV);
  typedef Vec<DT, V> VR;
  typedef typename VR::S S;

  auto rawv = rc<S>(raw);
  auto parv = rc<S>(partial) + n * DV;
  auto outv = rcw<S>(out) + n * DV;

  S pc[M];
  S cache[CACHE ? K * M : 1];
  float acc[NACC];
  UNROLL for (int i = 0; i < NACC; ++i) acc[i] = 0.0f;

  UNROLL for (int m = 0; m < M; ++m) {
    const uint j = tid + m * T;
    if (FULL || j < uint(DV)) {
      float w[V], p[V];
      load_w<V>(w_eff, j, w);
      pc[m] = parv[j];
      VR::unpack(pc[m], p);
      UNROLL for (int e = 0; e < V; ++e) {
        acc[K] += p[e] * w[e];
        acc[K + 1] += p[e] * p[e];
      }
      UNROLL for (int k = 0; k < K; ++k) {
        S rv = rawv[(k * NN + n) * DV + j];
        if constexpr (CACHE) cache[k * M + m] = rv;
        float r[V];
        VR::unpack(rv, r);
        UNROLL for (int e = 0; e < V; ++e) acc[k] += r[e] * w[e];
      }
    }
  }

  float wt[K + 1];
  tg_softmax<K, D, T>(acc, inv_rms, eps, NN, n, lane, sg, shm, wt);

  UNROLL for (int m = 0; m < M; ++m) {
    const uint j = tid + m * T;
    if (FULL || j < uint(DV)) {
      float o[V];
      VR::unpack(pc[m], o);
      UNROLL for (int e = 0; e < V; ++e) o[e] *= wt[K];
      UNROLL for (int k = 0; k < K; ++k) {
        S rv;
        if constexpr (CACHE) {
          rv = cache[k * M + m];
        } else {
          rv = rawv[(k * NN + n) * DV + j];
        }
        float r[V];
        VR::unpack(rv, r);
        UNROLL for (int e = 0; e < V; ++e) o[e] += wt[k] * r[e];
      }
      outv[j] = VR::pack(o);
    }
  }
}
"""

SOURCE = r"""
  const uint n = threadgroup_position_in_grid.y;
  const uint tid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  threadgroup float shm[(K + 2) * (T / 32)];
  if (V == 1 || vec_ok<DT, V>(raw, partial, w_eff, out)) {
    c2_body<DT, K, D, V, T, M, CACHE>(raw, inv_rms, partial, w_eff, eps, out, uint(N), n, tid, lane, sg, shm);
  } else {
    c2_body<DT, K, D, 1, T, (D + T - 1) / T, false>(raw, inv_rms, partial, w_eff, eps, out, uint(N), n, tid, lane, sg, shm);
  }
"""

_DT = {mx.float32: 0, mx.float16: 1, mx.bfloat16: 2}
_VEC_BYTES = 16  # widest load per thread
_TMAX = 1024
_BUDGET_BYTES = 128  # packed raw bytes cached per thread (K * M * V * itemsize)

_kernel = mx.fast.metal_kernel(
    name="c4_adaptive",
    input_names=["raw", "inv_rms", "partial", "w_eff", "eps", "N"],
    output_names=["out"],
    header=HEADER,
    source=SOURCE,
)

_eps_cache: dict = {}
_cfg_cache: dict = {}


def vec_width(D: int, itemsize: int) -> int:
    v = max(1, _VEC_BYTES // itemsize)
    while v > 1 and D % v:
        v //= 2
    return v


def config(K: int, D: int, itemsize: int, tmax: int = _TMAX, budget: int = _BUDGET_BYTES):
    V = vec_width(D, itemsize)
    DV = D // V
    M = -(-DV // tmax)
    T = min(tmax, 32 * -(-DV // (32 * M)))
    cache = K * M * V * itemsize <= budget
    return V, T, M, cache


def _combine(raw, inv_rms, partial_sum, w_eff, eps):
    K, D = raw.shape[0], raw.shape[-1]
    N = raw.size // (K * D)
    dt = partial_sum.dtype
    key = (dt, K, D)
    cfg = _cfg_cache.get(key)
    if cfg is None:
        V, T, M, cache = config(K, D, dt.size)
        tmpl = [("DT", _DT[dt]), ("K", K), ("D", D), ("V", V), ("T", T), ("M", M),
                ("CACHE", cache)]
        cfg = _cfg_cache.setdefault(key, (tmpl, T))
    tmpl, T = cfg
    eps_arr = _eps_cache.get(eps)
    if eps_arr is None:
        eps_arr = _eps_cache.setdefault(eps, mx.array([eps], dtype=mx.float32))
    return _kernel(
        inputs=[raw, inv_rms, partial_sum, w_eff, eps_arr, N],
        template=tmpl,
        grid=(T, N, 1),
        threadgroup=(T, 1, 1),
        output_shapes=[partial_sum.shape],
        output_dtypes=[dt],
    )[0]


_DECODE_N = 8
_compiled: dict = {}


def combine(raw, inv_rms, partial_sum, w_eff, eps):
    K, D = raw.shape[0], raw.shape[-1]
    if raw.size // max(1, K * D) > _DECODE_N:
        return _combine(raw, inv_rms, partial_sum, w_eff, eps)
    # eps is a python float baked into the trace, so keep one compiled fn per eps.
    fn = _compiled.get(eps)
    if fn is None:
        fn = _compiled.setdefault(
            eps, mx.compile(lambda r, i, p, w: _combine(r, i, p, w, eps))
        )
    return fn(raw, inv_rms, partial_sum, w_eff)
