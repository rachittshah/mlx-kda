"""Quick controlled A/B sweep for Kimi-K3 attn_res_combine on M4 Max.

Probes register cache budget (128 B vs 256 B), vector width (V=8 vs V=4),
max threadgroup size (512 vs 1024), and K-loop unrolling vs rolling.
Uses timing.time_many (inside gpu_benchmark_lock).
"""

from __future__ import annotations

import os
import sys

import mlx.core as mx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from kimi_k3_attn_res import baseline, task  # noqa: E402
from kimi_k3_attn_res.candidates import c2_regcache as c2  # noqa: E402
from kimi_k3_attn_res.timing import ring_size, time_many  # noqa: E402

HEADER_NOUNROLL = c2.HEADER.replace(
    "UNROLL for (int k = 0; k < K; ++k)",
    "for (int k = 0; k < K; ++k)",
)

_kern_no_unroll = mx.fast.metal_kernel(
    name="kimi_probe_nounroll",
    input_names=["raw", "inv_rms", "partial", "w_eff", "eps", "N"],
    output_names=["out"],
    header=HEADER_NOUNROLL,
    source=c2.SOURCE,
)


def make_variant(
    budget: int = 128,
    tmax: int = 1024,
    max_vec_bytes: int = 16,
    unroll_k: bool = True,
    compile_small: bool = False,
):
    kern = c2._kernel if unroll_k else _kern_no_unroll
    cfg_cache: dict = {}
    eps_cache: dict = {}
    compiled_cache: dict = {}

    def _run(raw, inv_rms, partial_sum, w_eff, eps):
        K, D = raw.shape[0], raw.shape[-1]
        N = raw.size // (K * D)
        dt = partial_sum.dtype
        key = (dt, K, D)
        cfg = cfg_cache.get(key)
        if cfg is None:
            v = max(1, max_vec_bytes // dt.size)
            while v > 1 and D % v:
                v //= 2
            dv = D // v
            m = -(-dv // tmax)
            t = min(tmax, 32 * -(-dv // (32 * m)))
            cache = K * m * v * dt.size <= budget
            tmpl = [("DT", c2._DT[dt]), ("K", K), ("D", D), ("V", v), ("T", t), ("M", m), ("CACHE", cache)]
            cfg = cfg_cache.setdefault(key, (tmpl, t))
        tmpl, t = cfg
        eps_arr = eps_cache.get(eps)
        if eps_arr is None:
            eps_arr = eps_cache.setdefault(eps, mx.array([eps], dtype=mx.float32))
        return kern(
            inputs=[raw, inv_rms, partial_sum, w_eff, eps_arr, N],
            template=tmpl,
            grid=(t, N, 1),
            threadgroup=(t, 1, 1),
            output_shapes=[partial_sum.shape],
            output_dtypes=[dt],
        )[0]

    def fn(raw, inv_rms, partial_sum, w_eff, eps):
        K, D = raw.shape[0], raw.shape[-1]
        if not compile_small or raw.size // max(1, K * D) > 8:
            return _run(raw, inv_rms, partial_sum, w_eff, eps)
        c = compiled_cache.get(eps)
        if c is None:
            c = compiled_cache.setdefault(eps, mx.compile(lambda r, i, p, w: _run(r, i, p, w, eps)))
        return c(raw, inv_rms, partial_sum, w_eff)

    return fn


def main() -> None:
    impls = {
        "baseline": baseline.baseline_attn_res_combine,
        "c2_b128_v16_t1024": make_variant(128, 1024, 16, True),
        "b256_v16_t1024": make_variant(256, 1024, 16, True),
        "b256_v16_t1024_nu": make_variant(256, 1024, 16, False),
        "b128_v8_t512_nu": make_variant(128, 512, 8, False),
        "b256_v8_t1024_nu": make_variant(256, 1024, 8, False),
        "b128_v16_t512_nu": make_variant(128, 512, 16, False),
    }
    wls = [
        w for w in task.WORKLOADS
        if w.name in (
            "K8_N128_D4096_bfloat16",
            "K8_N512_D4096_bfloat16",
            "K16_N128_D7168_bfloat16",
            "K16_N512_D7168_bfloat16",
            "K16_N512_D7168_float16",
        )
    ]
    for wl in wls:
        p = wl.params
        base_inputs = task.make_inputs(p, seed=0)
        ref = baseline.reference_attn_res_combine(*base_inputs)
        atol, rtol = task.tolerance(base_inputs[2].dtype)
        out_bytes = int(p["N"]) * int(p["D"]) * base_inputs[2].itemsize
        set_bytes = base_inputs[0].nbytes + base_inputs[2].nbytes
        for name, fn in impls.items():
            o = fn(*base_inputs).astype(mx.float32)
            mx.eval(o)
            assert mx.allclose(o, ref, atol=atol, rtol=rtol).item(), (name, wl.name)
        for mode in ("warm", "cold"):
            cold = mode == "cold"
            n_sets = ring_size(set_bytes, cold)
            if cold:
                K, N, D = int(p["K"]), int(p["N"]), int(p["D"])
                big_raw = mx.random.normal((n_sets, K, N, D)).astype(base_inputs[0].dtype)
                big_par = mx.random.normal((n_sets, N, D)).astype(base_inputs[2].dtype)
                sets = [(big_raw[s], base_inputs[1], big_par[s], base_inputs[3], base_inputs[4]) for s in range(n_sets)]
                mx.eval([s[0] for s in sets] + [s[2] for s in sets])
            else:
                sets = [base_inputs]
            res = time_many(impls, sets, out_bytes, rounds=7)
            bmin, bmed = res["baseline"]
            for name in impls:
                u, um = res[name]
                print(
                    f"{wl.name:24s} {mode:4s} {name:20s} min {u:7.2f} med {um:7.2f} us  x{bmin/u:5.2f} (med x{bmed/um:5.2f})",
                    flush=True,
                )
            del sets
            mx.clear_cache()


if __name__ == "__main__":
    main()
