"""`mlx-kda` command line: hardware, profile, verify, init, export-hf, leaderboard, install-skills."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any, List, Optional

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(
    name="mlx-kda",
    help="Kernel design tools for Apple Silicon and MLX: hardware query, SLC-cold profiling, 5-gate verification.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()

REPO_ROOT = Path(__file__).resolve().parents[2]


def _emit_json(data: Any) -> None:
    sys.stdout.write(json.dumps(data, indent=2, default=str) + "\n")


def _fmt(x: Any, digits: int = 1) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:,.{digits}f}"
    return str(x)


# --------------------------------------------------------------------------- hardware
@app.command()
def hardware(
    as_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON."),
    overhead: bool = typer.Option(False, "--overhead", help="Also measure the empty GPU dispatch floor."),
) -> None:
    """Show the live GPU, its matched SKU spec (DRAM GB/s, TFLOP/s, SLC) and Metal limits."""
    from mlx_kda.hardware import detect_hardware

    hw = detect_hardware()
    data = hw.to_dict()
    if overhead:
        from mlx_kda import native

        data["gpu_command_overhead"] = native.measure_gpu_command_overhead_us(200)
    if as_json:
        _emit_json(data)
        return
    info, spec = hw.gpu_info, hw.spec
    t = Table(title="mlx-kda hardware", show_header=False)
    t.add_column("field", style="bold")
    t.add_column("value")
    rows = [
        ("backend", hw.backend),
        ("chip", spec.name if spec else info.get("model") or info.get("name")),
        ("architecture", info.get("architecture")),
        ("Metal plugin", info.get("metal_plugin_name")),
        ("GPU cores", info.get("gpu_core_count")),
        ("peak DRAM bandwidth", f"{spec.dram_gbps:g} GB/s" if spec else None),
        ("peak FP32 / FP16 / BF16", f"{spec.fp32_tflops:g} / {spec.fp16_tflops:g} / {spec.bf16_tflops:g} TFLOP/s" if spec else None),
        ("SLC", f"{spec.slc_mb:g} MB" if spec else None),
        ("spec source", spec.source if spec else None),
        ("cold ring size", f"{hw.cold_ring_bytes / 2**20:.0f} MiB"),
        ("unified memory", info.get("has_unified_memory")),
        ("max threads / threadgroup", info.get("max_threads_per_threadgroup")),
        ("max threadgroup memory", info.get("max_threadgroup_memory_length")),
        ("recommended working set", _fmt((info.get("recommended_max_working_set_size") or 0) / 2**30, 1) + " GiB"),
        ("GPU timestamp counters", info.get("supports_gpu_timestamp_counter")),
        ("counter sets", ", ".join(info.get("counter_sets") or []) or None),
    ]
    stats = info.get("performance_statistics") or {}
    for key in ("Device Utilization %", "In use system memory", "Allocated PB Size", "recoveryCount"):
        if key in stats:
            rows.append((key, stats[key]))
    if overhead:
        o = data["gpu_command_overhead"]
        rows.append(("empty dispatch (GPU)", f"{_fmt((o.get('empty_dispatch_us') or {}).get('median'), 2)} us"))
        rows.append(("CPU round trip", f"{_fmt((o.get('cpu_roundtrip_us') or {}).get('median'), 2)} us"))
    for k, v in rows:
        t.add_row(k, _fmt(v))
    console.print(t)


# --------------------------------------------------------------------------- profile
def _print_profile(res: dict[str, Any]) -> None:
    hw = res["hardware"]
    console.print(
        f"[bold]{res['task']}[/bold] on {hw.get('name')} "
        f"(peak {_fmt(hw.get('peak_dram_gbps'), 0)} GB/s, {_fmt(hw.get('peak_fp32_tflops'))} TFLOP/s FP32, "
        f"cold ring {_fmt((hw.get('cold_ring_bytes') or 0) / 2**20, 0)} MiB, dispatch floor {_fmt(res.get('dispatch_floor_us'))} us)"
    )
    for wl in res["workloads"]:
        t = Table(title=f"workload {wl['name']}{' (holdout)' if wl.get('is_holdout') else ''}")
        for col in ("impl", "warm med us", "warm p95", "cold med us", "cold p95", "cold GB/s", "% DRAM", "% ALU", "waves", "max thr/tg", "tags"):
            t.add_column(col, justify="right" if col not in ("impl", "tags") else "left")
        for impl, e in wl["impls"].items():
            if "error" in e:
                t.add_row(impl, f"[red]{e['error']}[/red]", *[""] * 9)
                continue
            cr = e.get("cold_roofline") or e.get("warm_roofline") or {}
            occ = e.get("occupancy") or {}
            t.add_row(
                impl,
                _fmt((e.get("warm") or {}).get("median_us")), _fmt((e.get("warm") or {}).get("p95_us")),
                _fmt((e.get("cold") or {}).get("median_us")), _fmt((e.get("cold") or {}).get("p95_us")),
                _fmt(cr.get("achieved_gbps")), _fmt(cr.get("pct_dram_roofline")), _fmt(cr.get("pct_alu_roofline"), 2),
                _fmt(occ.get("waves"), 2), _fmt(occ.get("max_total_threads_per_threadgroup")),
                ", ".join(e.get("tags") or []),
            )
        console.print(t)
        if wl.get("speedups"):
            console.print("  speedups: " + ", ".join(f"{k}={v:.2f}x" for k, v in wl["speedups"].items()))


@app.command()
def profile(
    task_dir: Path = typer.Argument(..., help="Task directory containing task.py (get_task()) or a task.py path."),
    workload: Optional[List[str]] = typer.Option(None, "--workload", "-w", help="Workload name (repeatable)."),
    iters: int = typer.Option(50, "--iters", help="Timed iterations per measurement."),
    warmup: int = typer.Option(5, "--warmup"),
    no_cold: bool = typer.Option(False, "--no-cold", help="Skip the DRAM-cold ring measurement."),
    impl: Optional[List[str]] = typer.Option(None, "--impl", help="reference|compiled_reference|baseline|candidate"),
    out: Optional[Path] = typer.Option(None, "--out", help="Also write the JSON result here (for `leaderboard`)."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """SLC-warm and DRAM-cold latency, roofline, occupancy and diagnosis tags for a task."""
    from mlx_kda.harness import IMPLS, load_task, profile_task

    task = load_task(task_dir)
    res = profile_task(task, workload_names=workload or None, impls=tuple(impl) if impl else IMPLS,
                       iters=iters, warmup=warmup, cold=not no_cold)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2, default=str))
    if as_json:
        _emit_json(res)
    else:
        _print_profile(res)


# --------------------------------------------------------------------------- verify
@app.command()
def verify(
    task_dir: Path = typer.Argument(..., help="Task directory containing task.py or a task.py path."),
    fn: str = typer.Option("candidate", "--fn", help="candidate or baseline"),
    seeds: int = typer.Option(3, "--seeds", help="Number of seeds for the accuracy gate."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Run the 5 anti-reward-hacking gates. Exit code 1 when any gate fails."""
    from mlx_kda.harness import load_task
    from mlx_kda.verify import verify_task

    task = load_task(task_dir)
    report = verify_task(task, seeds=tuple(range(seeds)), fn=fn)
    data = report.to_dict()
    if as_json:
        _emit_json(data)
    else:
        t = Table(title=f"verify {task.name} ({fn})")
        t.add_column("gate")
        t.add_column("result")
        t.add_column("message")
        for g in report.gates:
            status = "[yellow]skip[/yellow]" if g.skipped else ("[green]pass[/green]" if g.passed else "[red]FAIL[/red]")
            t.add_row(g.gate, status, g.message)
        console.print(t)
        console.print("[green]all gates passed[/green]" if report.passed else "[red]verification failed[/red]")
    raise typer.Exit(0 if report.passed else 1)


# --------------------------------------------------------------------------- init
_TASK_TEMPLATE = '''\
"""{name}: KernelTask scaffold generated by `mlx-kda init`.

Edit reference_fn (ground truth), baseline_fn (stock MLX / mlx-lm) and the
candidate Metal kernel, then run:

    mlx-kda verify {name}
    mlx-kda profile {name}
"""

from __future__ import annotations

import mlx.core as mx

from mlx_kda.contract import DispatchConfig, KernelTask, WorkloadSpec

THREADGROUP = 256

SOURCE = """
    uint i = thread_position_in_grid.x;
    out[i] = x[i] * 2.0f + 1.0f;
"""

_kernel = None


def _get_kernel():
    global _kernel
    if _kernel is None:
        _kernel = mx.fast.metal_kernel(
            name="{ident}_candidate",
            input_names=["x"],
            output_names=["out"],
            source=SOURCE,
        )
    return _kernel


def reference_fn(x):
    return x * 2.0 + 1.0


def baseline_fn(x):
    return x * 2.0 + 1.0


def candidate_fn(x):
    n = x.size
    (out,) = _get_kernel()(
        inputs=[x],
        grid=(n, 1, 1),
        threadgroup=(THREADGROUP, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return out


def make_inputs(params, seed):
    key = mx.random.key(seed)
    return (mx.random.normal((params["n"],), key=key).astype(mx.float32),)


def candidate_dispatch(params):
    return DispatchConfig(
        kernel_name="{ident}_candidate",
        msl_source=SOURCE,
        grid=(params["n"], 1, 1),
        threadgroup=(THREADGROUP, 1, 1),
    )


def get_task() -> KernelTask:
    return KernelTask(
        name="{name}",
        title="{name} (scaffold: y = 2x + 1)",
        category="custom/elementwise",
        upstream_source="none (scaffold)",
        reference_fn=reference_fn,
        baseline_fn=baseline_fn,
        candidate_fn=candidate_fn,
        make_inputs=make_inputs,
        workloads=[
            WorkloadSpec("small", {{"n": 4096}}),
            WorkloadSpec("large", {{"n": 1 << 20}}),
            WorkloadSpec("holdout_odd", {{"n": 1_000_003}}, is_holdout=True),
        ],
        estimate_bytes=lambda p: 2 * 4 * p["n"],
        estimate_flops=lambda p: 2 * p["n"],
        atol=1e-5,
        rtol=1e-5,
        candidate_dispatch=candidate_dispatch,
        metadata={{
            "export": {{
                "input_names": ["x"],
                "output_names": ["out"],
                "grid": "elements",
                "output_like": 0,
                "threadgroup": [THREADGROUP, 1, 1],
                "ensure_row_contiguous": True,
            }},
        }},
    )
'''


@app.command()
def init(
    name: str = typer.Argument(..., help="Task name; becomes the directory name."),
    directory: Path = typer.Option(Path("."), "--dir", help="Parent directory."),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing task.py."),
) -> None:
    """Scaffold a task directory with a working task.py (reference, baseline, Metal candidate)."""
    target = directory / name
    task_py = target / "task.py"
    if task_py.exists() and not force:
        console.print(f"[red]{task_py} exists; pass --force to overwrite[/red]")
        raise typer.Exit(1)
    target.mkdir(parents=True, exist_ok=True)
    ident = "".join(c if c.isalnum() else "_" for c in name)
    task_py.write_text(_TASK_TEMPLATE.format(name=name, ident=ident))
    (target / "README.md").write_text(textwrap.dedent(f"""\
        # {name}

        Kernel task scaffold. `task.py` defines `get_task()` returning a `KernelTask`.

        ```bash
        mlx-kda verify {target}
        mlx-kda profile {target} --json --out runs/{name}.json
        ```
        """))
    console.print(f"created {task_py}")


# --------------------------------------------------------------------------- export-hf
@app.command("export-hf")
def export_hf(
    task_dir: Path = typer.Argument(..., help="Task directory containing task.py."),
    out_dir: Path = typer.Argument(..., help="Output directory for the Hugging Face kernels package."),
    repo_id: Optional[str] = typer.Option(None, "--repo-id"),
    version: str = typer.Option("0.1.0", "--version"),
    overwrite: bool = typer.Option(False, "--overwrite"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Verify the candidate, then package it as a Hugging Face `kernels`-style Metal kernel."""
    from mlx_kda.exporter import export_hf_kernel
    from mlx_kda.harness import load_task
    from mlx_kda.verify import verify_task

    task = load_task(task_dir)
    report = verify_task(task)
    if not report.passed:
        console.print("[red]verification failed; refusing to export[/red]")
        if as_json:
            _emit_json({"exported": False, "verify": report.to_dict()})
        raise typer.Exit(1)
    manifest = export_hf_kernel(task, out_dir, report=report, repo_id=repo_id, version=version, overwrite=overwrite)
    if as_json:
        _emit_json({"exported": True, "out_dir": str(out_dir), "manifest": manifest})
    else:
        console.print(f"[green]exported[/green] {task.name} -> {out_dir}")


# --------------------------------------------------------------------------- leaderboard
def _leaderboard_rows(runs_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for f in sorted(runs_dir.rglob("*.json")):
        try:
            res = json.loads(f.read_text())
        except Exception:
            continue
        if not isinstance(res, dict) or "workloads" not in res:
            continue
        chip = (res.get("hardware") or {}).get("name")
        for wl in res["workloads"]:
            impls = wl.get("impls") or {}
            for impl, e in impls.items():
                if not isinstance(e, dict) or "error" in e:
                    continue
                cold = (e.get("cold") or {}).get("median_us")
                warm = (e.get("warm") or {}).get("median_us")
                base = (impls.get("baseline") or {})
                base_cold = (base.get("cold") or {}).get("median_us")
                roof = e.get("cold_roofline") or e.get("warm_roofline") or {}
                rows.append({
                    "task": res.get("task"), "workload": wl.get("name"), "impl": impl, "chip": chip,
                    "cold_median_us": cold, "warm_median_us": warm,
                    "pct_dram_roofline": roof.get("pct_dram_roofline"),
                    "speedup_vs_baseline_cold": (base_cold / cold) if (base_cold and cold) else None,
                    "tags": e.get("tags") or [], "file": f.name,
                })
    rows.sort(key=lambda r: (r["task"] or "", r["workload"] or "", r["cold_median_us"] or r["warm_median_us"] or 1e30))
    return rows


@app.command()
def leaderboard(
    runs_dir: Path = typer.Argument(Path("runs"), help="Directory of `profile --out` JSON files."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Rank implementations per task/workload by DRAM-cold median latency."""
    if not runs_dir.exists():
        console.print(f"[red]{runs_dir} does not exist[/red]")
        raise typer.Exit(1)
    rows = _leaderboard_rows(runs_dir)
    if as_json:
        _emit_json(rows)
        return
    t = Table(title=f"leaderboard ({runs_dir})")
    for col in ("task", "workload", "impl", "chip", "cold med us", "warm med us", "% DRAM", "vs baseline (cold)", "tags"):
        t.add_column(col)
    for r in rows:
        t.add_row(r["task"], r["workload"], r["impl"], _fmt(r["chip"]), _fmt(r["cold_median_us"]),
                  _fmt(r["warm_median_us"]), _fmt(r["pct_dram_roofline"]),
                  f"{r['speedup_vs_baseline_cold']:.2f}x" if r["speedup_vs_baseline_cold"] else "-",
                  ", ".join(r["tags"]))
    console.print(t)


# --------------------------------------------------------------------------- install-skills
@app.command("install-skills")
def install_skills(
    check: bool = typer.Option(False, "--check"),
    uninstall: bool = typer.Option(False, "--uninstall"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    target: str = typer.Option("all", "--target", help="claude | agents | all"),
    script: Optional[Path] = typer.Option(None, "--script", help="Path to install_skills.sh (defaults to the repo copy)."),
) -> None:
    """Install the metal-profile-skill and mlx-kernel-wiki agent skills (wraps scripts/install_skills.sh)."""
    sh = script or (REPO_ROOT / "scripts" / "install_skills.sh")
    if not sh.is_file():
        console.print(f"[red]install script not found at {sh}; run from a git checkout of mlx-kda[/red]")
        raise typer.Exit(2)
    args = ["bash", str(sh)]
    if check:
        args.append("--check")
    if uninstall:
        args.append("--uninstall")
    if dry_run:
        args.append("--dry-run")
    args += ["--target", target]
    proc = subprocess.run(args, capture_output=True, text=True, check=False)
    if proc.stdout:
        typer.echo(proc.stdout, nl=False)
    if proc.stderr:
        typer.echo(proc.stderr, nl=False, err=True)
    raise typer.Exit(proc.returncode)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
