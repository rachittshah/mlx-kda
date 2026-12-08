"""End-to-end Qwen3.5 benchmark: stock mlx-lm vs patch_qwen35_model on real checkpoints.

For every model this script loads TWO copies of the same 4-bit checkpoint
(one stock, one patched), then:

  1. Parity. Free-running greedy decode from a chat prompt (token match rate
     and first divergence), plus a teacher-forced check that feeds the stock
     tokens to both models and compares logits step by step, and compares
     the final conv state (cache[0]) and recurrent state (cache[1]) of every
     GatedDeltaNet layer.
  2. Speed. Interleaved rounds (stock, patched, stock, patched, ...) of
     prefill (P prompt tokens) and fixed-length greedy decode (N tokens)
     through `mlx_lm.generate.generate_step`, the same loop that
     `mlx_lm.generate` / `stream_generate` use. Median of the rounds.

Every timed region runs under `gpu_benchmark_lock()`.

Usage:
    python benchmark_e2e.py                       # all tiers found in the HF cache
    python benchmark_e2e.py --models mlx-community/Qwen3.5-0.8B-4bit --rounds 5
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import mlx_lm  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402
from mlx_lm.generate import generate_step  # noqa: E402

from mlx_kda.lock import gpu_benchmark_lock  # noqa: E402
from qwen35_fast_1_9b.patcher import FALLBACK_STATS, patch_qwen35_model, reset_stats  # noqa: E402

DEFAULT_MODELS = [
    ("1-4B", "mlx-community/Qwen3.5-0.8B-4bit"),
    ("1-4B", "mlx-community/Qwen3.5-2B-4bit"),
    ("1-4B", "mlx-community/Qwen3.5-4B-4bit"),
    ("4-9B", "mlx-community/Qwen3.5-9B-4bit"),
]

CHAT_PROMPT = "Explain in plain English how a steam locomotive turns burning coal into motion. Use three short paragraphs."

FILLER = (
    "The railway reached the valley in the spring of 1887. Farmers who had hauled grain by cart for "
    "three days could now ship it to the coast overnight, and the town grew around the station. "
)


def greedy(logits: mx.array) -> mx.array:
    return mx.argmax(logits, axis=-1)


def power_state() -> str:
    try:
        batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
        pm = subprocess.run(["pmset", "-g"], capture_output=True, text=True).stdout
        src = "Battery" if "Battery Power" in batt else "AC"
        lp = "lowpower" if ("lowpowermode         1" in pm or "powermode            1" in pm) else "normal"
        return f"{src}/{lp}"
    except Exception:  # pragma: no cover
        return "unknown"


def device_label() -> str:
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except Exception:  # pragma: no cover
        chip = platform.processor()
    mem_gb = mx.device_info().get("memory_size", 0) / 2**30
    return f"{chip} {mem_gb:.0f}GB"


def chat_ids(tok) -> list[int]:
    msgs = [{"role": "user", "content": CHAT_PROMPT}]
    try:
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    return tok.encode(text)


def filler_ids(tok, n: int) -> list[int]:
    ids: list[int] = []
    while len(ids) < n:
        ids += tok.encode(FILLER)
    return ids[:n]


def run_decode(model, prompt: list[int], n_tokens: int):
    """Mirror stream_generate's timing: prompt tps up to the first token, then decode tps."""
    tokens: list[int] = []
    tic = time.perf_counter()
    t_first = None
    for i, (tok, _) in enumerate(generate_step(mx.array(prompt), model, max_tokens=n_tokens, sampler=greedy)):
        tokens.append(int(tok))
        if i == 0:
            t_first = time.perf_counter()
    t_end = time.perf_counter()
    prefill_tps = len(prompt) / (t_first - tic)
    decode_tps = (len(tokens) - 1) / (t_end - t_first)
    return tokens, prefill_tps, decode_tps


def teacher_forced(stock, patched, prompt: list[int], forced: list[int]):
    from mlx_lm.models.cache import make_prompt_cache

    cs, cp = make_prompt_cache(stock), make_prompt_cache(patched)
    x = mx.array(prompt)[None]
    agree, max_diff, max_ref, n_steps = 0, 0.0, 0.0, 0
    for t in [None, *forced]:
        if t is not None:
            x = mx.array([[t]])
        a32 = stock(x, cache=cs)[:, -1].astype(mx.float32)
        b32 = patched(x, cache=cp)[:, -1].astype(mx.float32)
        mx.eval(a32, b32, [c.state for c in cs], [c.state for c in cp])
        n_steps += 1
        agree += int(mx.argmax(a32).item() == mx.argmax(b32).item())
        max_diff = max(max_diff, mx.max(mx.abs(a32 - b32)).item())
        max_ref = max(max_ref, mx.max(mx.abs(a32)).item())
    conv_diff, rec_diff, n_ssm = 0.0, 0.0, 0
    for a, b in zip(cs, cp):
        if hasattr(a, "keys"):
            continue
        n_ssm += 1
        conv_diff = max(conv_diff, mx.max(mx.abs(a[0].astype(mx.float32) - b[0].astype(mx.float32))).item())
        rec_diff = max(rec_diff, mx.max(mx.abs(a[1] - b[1])).item())
    return {
        "tf_steps": n_steps,
        "tf_argmax_agree": agree / n_steps,
        "tf_max_logit_abs_diff": max_diff,
        "tf_max_logit_abs": max_ref,
        "tf_conv_state_max_abs_diff": conv_diff,
        "tf_recurrent_state_max_abs_diff": rec_diff,
        "tf_gdn_caches_compared": n_ssm,
    }


def bench_model(tier: str, repo: str, args) -> tuple[list[dict], dict]:
    print(f"\n=== {repo} ===", flush=True)
    stock, tok = mlx_lm.load(repo)
    mx.eval(stock.parameters())
    patched, _ = mlx_lm.load(repo)
    mx.eval(patched.parameters())
    summary = patch_qwen35_model(patched, fuse_projections=not args.kernels_only)
    print("patch summary:", summary, flush=True)
    weight_gb = sum(v.nbytes for _, v in tree_flatten(stock.parameters())) / 1e9
    mx.reset_peak_memory()

    # ---- parity -------------------------------------------------------
    cprompt = chat_ids(tok)
    with gpu_benchmark_lock():
        reset_stats()
        s_ids, _, _ = run_decode(stock, cprompt, args.parity_tokens)
        p_ids, _, _ = run_decode(patched, cprompt, args.parity_tokens)
        fused_calls = FALLBACK_STATS["fused_gdn_calls"]
        fallbacks = FALLBACK_STATS["stock_lengths_path"]
        tf = teacher_forced(stock, patched, cprompt, s_ids[: args.tf_steps])
    match = sum(a == b for a, b in zip(s_ids, p_ids)) / len(s_ids)
    first_div = next((i for i, (a, b) in enumerate(zip(s_ids, p_ids)) if a != b), None)
    s_text, p_text = tok.decode(s_ids), tok.decode(p_ids)
    print(f"greedy match {match:.4f} first divergence {first_div}; fused GDN calls {fused_calls}, fallbacks {fallbacks}")
    print("teacher forced:", json.dumps(tf))
    print("stock  :", s_text[:300].replace("\n", " "))
    print("patched:", p_text[:300].replace("\n", " "))

    # ---- speed --------------------------------------------------------
    fprompt = filler_ids(tok, args.prefill_tokens)
    times = {"stock": {"prefill": [], "decode": []}, "patched": {"prefill": [], "decode": []}}
    with gpu_benchmark_lock():
        for m in (stock, patched):  # warm up kernels and allocator
            run_decode(m, fprompt, 16)
        for r in range(args.rounds):
            order = [("stock", stock), ("patched", patched)] if r % 2 == 0 else [("patched", patched), ("stock", stock)]
            for name, m in order:
                _, ptps, dtps = run_decode(m, fprompt, args.decode_tokens)
                times[name]["prefill"].append(ptps)
                times[name]["decode"].append(dtps)
    peak = mx.get_peak_memory() / 1e9

    rows = []
    date = dt.date.today().isoformat()
    for name in ("stock", "patched"):
        rows.append(
            {
                "date": date,
                "device": device_label(),
                "power_state": power_state(),
                "tier": tier,
                "model": repo,
                "variant": "mlx-lm 0.32.2 stock"
                if name == "stock"
                else ("patch_qwen35_model(kernels_only)" if args.kernels_only else "patch_qwen35_model"),
                "layers": summary["layers"],
                "gdn_layers": summary["gdn_layers_patched"],
                "weights_gb": round(weight_gb, 2),
                "prefill_tokens": args.prefill_tokens,
                "prefill_tok_s": round(statistics.median(times[name]["prefill"]), 1),
                "decode_tokens": args.decode_tokens,
                "decode_tok_s": round(statistics.median(times[name]["decode"]), 1),
                "decode_tok_s_all": ";".join(f"{x:.1f}" for x in times[name]["decode"]),
                "prefill_tok_s_all": ";".join(f"{x:.1f}" for x in times[name]["prefill"]),
                "rounds": args.rounds,
                "greedy_match": round(match, 4),
                "first_divergence": first_div if first_div is not None else "",
                "tf_argmax_agree": round(tf["tf_argmax_agree"], 4),
                "tf_max_logit_abs_diff": round(tf["tf_max_logit_abs_diff"], 4),
                "tf_conv_state_max_abs_diff": tf["tf_conv_state_max_abs_diff"],
                "tf_recurrent_state_max_abs_diff": round(tf["tf_recurrent_state_max_abs_diff"], 6),
                "fused_gdn_calls": fused_calls,
                "fallback_calls": fallbacks,
                "peak_mem_gb": round(peak, 2),
            }
        )
    s, p = rows
    print(
        f"decode  stock {s['decode_tok_s']} tok/s  patched {p['decode_tok_s']} tok/s  x{p['decode_tok_s'] / s['decode_tok_s']:.3f}\n"
        f"prefill stock {s['prefill_tok_s']} tok/s  patched {p['prefill_tok_s']} tok/s  x{p['prefill_tok_s'] / s['prefill_tok_s']:.3f}",
        flush=True,
    )
    samples = {"model": repo, "prompt": CHAT_PROMPT, "stock": s_text, "patched": p_text}
    del stock, patched
    mx.clear_cache()
    return rows, samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--prefill-tokens", type=int, default=512)
    ap.add_argument("--decode-tokens", type=int, default=256)
    ap.add_argument("--parity-tokens", type=int, default=128)
    ap.add_argument("--tf-steps", type=int, default=64)
    ap.add_argument("--kernels-only", action="store_true")
    ap.add_argument("--csv", default=str(HERE / "benchmark.csv"))
    ap.add_argument("--samples", default=str(HERE / "docs" / "samples.json"))
    args = ap.parse_args()

    models = DEFAULT_MODELS if not args.models else [("1-4B" if "9B" not in m else "4-9B", m) for m in args.models]
    all_rows, all_samples = [], []
    for tier, repo in models:
        rows, samples = bench_model(tier, repo, args)
        all_rows += rows
        all_samples.append(samples)

    with open(args.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    Path(args.samples).parent.mkdir(parents=True, exist_ok=True)
    Path(args.samples).write_text(json.dumps(all_samples, indent=2, ensure_ascii=False) + "\n")
    print(f"\nwrote {args.csv} and {args.samples}")


if __name__ == "__main__":
    main()
