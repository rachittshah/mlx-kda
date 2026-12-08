"""SLC-warm and DRAM-cold timing harness for the gated delta example.

Every timing burst runs under ``mlx_kda.lock.gpu_benchmark_lock`` and lasts
well under 1.5 s, so parallel workers never share the GPU while measuring.

Modes
-----
warm : the same input set is reused for every call, so q/k/v/g/beta/state sit
       in the M4 Max system level cache after the first call.
cold : calls rotate through a ring of distinct input sets whose total size is
       at least ``COLD_RING_BYTES`` (192 MB, several times the SLC), so each
       call streams its inputs (including the recurrent state) from DRAM.

Method
------
Timing covers ``mx.eval`` only: the Python graph for k calls is built first,
then evaluated in one go, and the wall time is divided by k. Implementations
are interleaved round by round inside each locked burst (A B C A B C ...), so
clock ramps or background load hit all of them alike. The reported number is
the median over ``bursts * rounds`` samples. Calls inside one eval are
independent, so this is a throughput figure; on this machine it matched a
state-chained (serial) loop within noise.
"""

from __future__ import annotations

import math
import statistics
import time
from typing import Any, Callable, Mapping, Sequence

import mlx.core as mx

try:
    from mlx_kda.lock import gpu_benchmark_lock
except ImportError:  # pragma: no cover
    import contextlib

    gpu_benchmark_lock = contextlib.nullcontext  # type: ignore[assignment]

COLD_RING_BYTES = 192 * 1024 * 1024
BURST_S = 1.0  # measured work per locked burst, inside the 1.5 s budget
OUT_BYTES_BUDGET = 384 * 1024 * 1024


def nbytes(x: Any) -> int:
    return 0 if x is None else int(x.nbytes)


def set_bytes(inputs: Sequence[Any]) -> int:
    return sum(nbytes(x) for x in inputs)


def _clone(x: Any) -> Any:
    if x is None:
        return None
    if x.dtype == mx.bool_:
        return mx.logical_and(x, x)
    return mx.add(x, mx.zeros((), dtype=x.dtype))


def make_ring(inputs: Sequence[Any], ring_bytes: int = COLD_RING_BYTES) -> list:
    per = max(1, set_bytes(inputs))
    n = max(2, math.ceil(ring_bytes / per))
    ring = [tuple(inputs)]
    for _ in range(n - 1):
        ring.append(tuple(_clone(x) for x in inputs))
    mx.eval([x for s in ring for x in s if x is not None])
    return ring


def _run(fn: Callable, ring: Sequence[tuple], start: int, k: int, wall: bool = False):
    """Build k calls, then time only their evaluation (or build + eval if wall)."""
    outs = []
    n = len(ring)
    tb = time.perf_counter()
    for i in range(k):
        outs.append(fn(*ring[(start + i) % n]))
    t0 = time.perf_counter()
    mx.eval(outs)
    t1 = time.perf_counter()
    return (t1 - tb) if wall else (t1 - t0)


def compare(
    fns: Mapping[str, Callable],
    ring: Sequence[tuple],
    out_bytes_per_call: int,
    bursts: int = 3,
    rounds: int = 5,
    max_calls: int = 2000,
) -> dict:
    """Median microseconds per call for each fn, interleaved, under the GPU lock."""
    names = list(fns)
    ks: dict = {}
    samples: dict = {n: [] for n in names}
    cursor = 0
    for burst in range(bursts):
        with gpu_benchmark_lock():
            if burst == 0:
                probes = {}
                for n in names:
                    _run(fns[n], ring, 0, 2)  # compile + first touch
                    # Size bursts by wall time (graph build + eval) so the lock
                    # is never held longer than the budget.
                    probes[n] = _run(fns[n], ring, 0, 4, wall=True) / 4
                per_sample = BURST_S / (rounds * len(names))
                cap = max(4, OUT_BYTES_BUDGET // max(1, out_bytes_per_call))
                for n in names:
                    k = int(per_sample / max(probes[n], 1e-7))
                    ks[n] = max(4, min(k, max_calls, cap))
                # Share one batch size k across all compared implementations so
                # Metal dispatch amortization is strictly identical.
                shared_k = min(ks.values())
                for n in names:
                    ks[n] = shared_k
            # ~50 ms spin so the GPU clock is up before the first sample.
            _run(fns[names[0]], ring, 0, max(4, ks[names[0]] // 2))
            for _ in range(rounds):
                for n in names:
                    samples[n].append(_run(fns[n], ring, cursor, ks[n]) / ks[n])
                    cursor += ks[n]
    return {n: statistics.median(v) * 1e6 for n, v in samples.items()}


def bench_pair(
    fns: Mapping[str, Callable],
    inputs: Sequence[Any],
    out_bytes_per_call: int,
    modes: Sequence[str] = ("warm", "cold"),
    bursts: int = 3,
    rounds: int = 5,
) -> dict:
    """Time several implementations on one workload in warm and cold modes.

    Returns ``{(name, mode): microseconds}``.
    """
    res: dict = {}
    for mode in modes:
        ring = [tuple(inputs)] if mode == "warm" else make_ring(inputs)
        r = compare(fns, ring, out_bytes_per_call, bursts=bursts, rounds=rounds)
        for n, us in r.items():
            res[(n, mode)] = us
        del ring
    return res


def _power_state() -> str:
    import subprocess

    try:
        batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=2).stdout
        pm = subprocess.run(["pmset", "-g"], capture_output=True, text=True, timeout=2).stdout
        src = "Battery" if "Battery Power" in batt else "AC"
        low_power = ("lowpowermode         1" in pm) or ("powermode            1" in pm)
        lp = "/lowpower" if low_power else ""
        return f"{src}{lp}"
    except Exception:
        return "unknown"


def main() -> int:
    import argparse
    import csv
    import sys
    from pathlib import Path

    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    import baseline  # noqa: E402
    import kernels  # noqa: E402
    import task as task_mod  # noqa: E402

    ap = argparse.ArgumentParser(description="Benchmark gated_delta_kda warm & SLC-cold vs mlx-lm.")
    ap.add_argument("--csv", type=Path, default=here / "benchmark.csv")
    ap.add_argument("--bursts", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=5)
    args = ap.parse_args()

    t = task_mod.get_task()
    pwr = _power_state()
    fns = {"baseline": baseline.baseline_gated_delta, "candidate": kernels.gated_delta_kda}
    rows = []
    for w in t.workloads:
        p = dict(w.params)
        ins = t.make_inputs(p, 0)
        ob = ins[5].nbytes + ins[2].nbytes
        ring = make_ring(ins)
        ring_mb = round(len(ring) * set_bytes(ins) / (1024 * 1024), 1)
        cold_r = compare(fns, ring, ob, bursts=args.bursts, rounds=args.rounds)
        del ring
        warm_r = compare(fns, [tuple(ins)], ob, bursts=args.bursts, rounds=args.rounds)
        info = kernels.dispatch_info(
            int(p["B"]), int(p["T"]), int(p["Hk"]), int(p["Hv"]), int(p["Dk"]), int(p["Dv"]),
            dtype=str(p.get("dtype", "bfloat16")),
            vector_gate=bool(p.get("vector_gate", True)),
            masked=bool(p.get("masked", False)),
        )
        tile = info["tile"]
        tile_str = f"LPR{tile.lpr}_RPL{tile.rpl}_SGT{info['threadgroup'][1]}"
        wb, wc = warm_r["baseline"], warm_r["candidate"]
        cb, cc = cold_r["baseline"], cold_r["candidate"]
        ws, cs = wb / wc, cb / cc
        print(
            f"{w.name:24s} warm {wb:7.2f}->{wc:7.2f}us ({ws:.2f}x) | "
            f"cold {cb:7.2f}->{cc:7.2f}us ({cs:.2f}x) [ring={ring_mb}MB {tile_str}]",
            flush=True,
        )
        rows.append({
            "workload": w.name,
            "is_holdout": str(w.is_holdout),
            "B": p["B"],
            "T": p["T"],
            "Hk": p["Hk"],
            "Hv": p["Hv"],
            "Dk": p["Dk"],
            "Dv": p["Dv"],
            "dtype": p.get("dtype", "bfloat16"),
            "masked": str(bool(p.get("masked", False))),
            "warm_base_us": f"{wb:.3f}",
            "warm_cand_us": f"{wc:.3f}",
            "warm_speedup": f"{ws:.3f}",
            "cold_base_us": f"{cb:.3f}",
            "cold_cand_us": f"{cc:.3f}",
            "cold_speedup": f"{cs:.3f}",
            "cold_ring_mb": f"{ring_mb:.1f}",
            "cand_tile": tile_str,
            "power_state": pwr,
        })

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
