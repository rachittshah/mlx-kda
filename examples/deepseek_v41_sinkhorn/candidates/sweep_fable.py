"""Layout sweep for the cooperative sinkhorn kernel (how c4's table was chosen).

Builds variants from ``c4_adaptive.make_sinkhorn`` and times them round-robin
with the baseline through ``timing.time_many`` (inside the shared GPU lock).

    .venv/bin/python examples/deepseek_v41_sinkhorn/candidates/sweep_fable.py \
        --hc 16 --e 8 16 32 64 256 --workloads HC16_

Variant names are ``e<E>`` (elements per lane), with optional ``_tg<T>``
(threads per threadgroup), ``_<math_mode>``, ``_r<recip>`` (how the reciprocal
is written) and ``_scalario`` (float instead of float4 loads and stores)
suffixes. ``--e 0`` is the scalar fallback.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys

import mlx.core as mx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import baseline  # noqa: E402
import task  # noqa: E402
from timing import ring_size, time_many  # noqa: E402

ATOL, RTOL = 1e-5, 1e-4


def load_c4():
    spec = importlib.util.spec_from_file_location(
        "sinkhorn_sweep_c4", os.path.join(HERE, "c4_adaptive.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hc", type=int, required=True)
    ap.add_argument("--e", type=int, nargs="+", required=True, help="elements per lane; 0 = scalar")
    ap.add_argument("--tg", type=int, nargs="*", default=[256])
    ap.add_argument("--math", nargs="*", default=["default"], help="default safe relaxed fast")
    ap.add_argument("--recip", nargs="*", default=["op"], help="op fast precise")
    ap.add_argument("--io", nargs="*", default=["vec"], help="vec scalar (float4 or float loads/stores)")
    ap.add_argument("--reshape", nargs="*", default=["yes"], help="yes no (reshape to [N,HC,HC] or not)")
    ap.add_argument("--workloads", nargs="*", default=None, help="name prefixes")
    ap.add_argument("--n", type=int, nargs="*", default=None, help="extra N values (with --iters)")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--modes", nargs="*", default=["warm"])
    ap.add_argument("--rounds", type=int, default=7)
    args = ap.parse_args()

    c4 = load_c4()
    impls = {"baseline": baseline.baseline_sinkhorn}
    for e in args.e:
        for tg in args.tg:
            for math in args.math:
                for recip in args.recip:
                    for io, rs in ((i, r) for i in args.io for r in args.reshape):
                        name = f"e{e}"
                        if len(args.tg) > 1:
                            name += f"_tg{tg}"
                        if len(args.math) > 1 or math != "default":
                            name += f"_{math}"
                        if len(args.recip) > 1 or recip != "op":
                            name += f"_r{recip}"
                        if len(args.io) > 1 or io != "vec":
                            name += f"_{io}io"
                        if len(args.reshape) > 1 or rs != "yes":
                            name += "_reshape" if rs == "yes" else "_noreshape"
                        impls[name] = c4.make_sinkhorn(
                            f"ds41_sweep_{name}",
                            (lambda hc, e=e: e),
                            tg=tg,
                            math_mode=None if math == "default" else math,
                            recip=recip,
                            vec_io=io == "vec",
                            reshape=rs == "yes",
                        )

    params = []
    if args.workloads:
        for w in task.WORKLOADS:
            if w.params["HC"] == args.hc and any(w.name.startswith(p) for p in args.workloads):
                params.append((w.name, dict(w.params)))
    for n in args.n or []:
        params.append((f"HC{args.hc}_N{n}_IT{args.iters}", {"HC": args.hc, "N": n, "ITERS": args.iters}))
    if not params:
        params = [(w.name, dict(w.params)) for w in task.WORKLOADS if w.params["HC"] == args.hc]

    for wl_name, p in params:
        comb, iters, eps = task.make_inputs(p, seed=0)
        ref = baseline.reference_sinkhorn(comb, iters, eps)
        errs = {}
        for name, fn in impls.items():
            out = fn(comb, iters, eps)
            mx.eval(out)
            diff = mx.abs(out - ref)
            errs[name] = (
                float(diff.max().item()),
                float((diff / (ATOL + RTOL * mx.abs(ref))).max().item()),
            )
        for mode in args.modes:
            cold = mode == "cold"
            n_sets = ring_size(comb.nbytes, cold)
            if cold:
                hc, n = int(p["HC"]), int(p["N"])
                big = mx.softmax(mx.random.normal((n_sets, n, hc, hc)) * 2.0, axis=-1) + task.HC_EPS
                sets = [(big[s], iters, eps) for s in range(n_sets)]
                mx.eval([s[0] for s in sets])
            else:
                sets = [(comb, iters, eps)]
            res = time_many(impls, sets, comb.nbytes, rounds=args.rounds)
            b_min, b_med = res["baseline"]
            for name in impls:
                us, med = res[name]
                e_abs, e_tol = errs[name]
                print(
                    f"{wl_name:20s} {mode:4s} {name:20s} min {us:9.2f} med {med:9.2f} us "
                    f"x{b_min / us:6.2f} (med x{b_med / med:6.2f}) err={e_abs:.1e} ({e_tol:.2f} tol)",
                    flush=True,
                )
            del sets
            mx.clear_cache()


if __name__ == "__main__":
    main()
