"""Tests for the `mlx-kda` CLI commands."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from typer.testing import CliRunner

from conftest import requires_metal
from mlx_kda.cli import app
from mlx_kda.exporter import verify_export

runner = CliRunner()


def test_cli_hardware_json():
    res = runner.invoke(app, ["hardware", "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert "backend" in data and "gpu_info" in data and "cold_ring_bytes" in data
    if data["backend"] == "metal":
        assert data["gpu_info"]["available"] is True
        assert data["spec"] is not None


@requires_metal
def test_cli_init_verify_profile_export_leaderboard(tmp_path):
    task_dir = tmp_path / "my_kern"
    r_init = runner.invoke(app, ["init", "my_kern", "--dir", str(tmp_path)])
    assert r_init.exit_code == 0, r_init.output
    assert (task_dir / "task.py").is_file()

    # Running init again without --force fails cleanly.
    r_dup = runner.invoke(app, ["init", "my_kern", "--dir", str(tmp_path)])
    assert r_dup.exit_code == 1

    r_ver = runner.invoke(app, ["verify", str(task_dir), "--seeds", "2", "--json"])
    assert r_ver.exit_code == 0, r_ver.output
    ver_data = json.loads(r_ver.stdout)
    assert ver_data["passed"] is True
    assert set(ver_data["summary"]) == {"accuracy", "strided", "canary", "special_values", "determinism"}

    runs_dir = tmp_path / "runs"
    prof_out = runs_dir / "my_kern.json"
    r_prof = runner.invoke(
        app,
        ["profile", str(task_dir), "--workload", "small", "--iters", "8", "--warmup", "2",
         "--no-cold", "--impl", "baseline", "--impl", "candidate", "--out", str(prof_out), "--json"],
    )
    assert r_prof.exit_code == 0, r_prof.output
    prof_data = json.loads(r_prof.stdout)
    assert prof_data["task"] == "my_kern"
    assert prof_out.is_file()

    exp_dir = tmp_path / "hf_out"
    r_exp = runner.invoke(app, ["export-hf", str(task_dir), str(exp_dir), "--repo-id", "org/my-kern", "--json"])
    assert r_exp.exit_code == 0, r_exp.output
    exp_data = json.loads(r_exp.stdout)
    assert exp_data["exported"] is True
    assert verify_export(exp_dir)["ok"] is True

    r_lb = runner.invoke(app, ["leaderboard", str(runs_dir), "--json"])
    assert r_lb.exit_code == 0, r_lb.output
    rows = json.loads(r_lb.stdout)
    assert len(rows) == 2
    assert {row["impl"] for row in rows} == {"baseline", "candidate"}


def test_cli_install_skills_passes_flags(tmp_path):
    fake_sh = tmp_path / "install_skills.sh"
    fake_sh.write_text("#!/usr/bin/env bash\necho \"ARGS:$*\"\n")
    r = runner.invoke(app, ["install-skills", "--check", "--dry-run", "--target", "claude", "--script", str(fake_sh)])
    assert r.exit_code == 0, r.output
    assert "ARGS:--check --dry-run --target claude" in r.stdout


def test_cli_entrypoint_smoke():
    """Invoke `python -m mlx_kda.cli hardware --json` with worktree src on PYTHONPATH."""
    src = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ, PYTHONPATH=str(src))
    proc = subprocess.run(
        [sys.executable, "-m", "mlx_kda.cli", "hardware", "--json"],
        capture_output=True, text=True, env=env, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert "backend" in data
