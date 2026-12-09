"""Tests for Gate 6 (`vjp_grad`) and `mlx-kda init --template` scaffolds."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from conftest import requires_metal
from mlx_kda.cli import app
from mlx_kda.harness import load_task
from mlx_kda.templates import TEMPLATE_NAMES
from mlx_kda.verify import ALL_GATE_NAMES, GATE_NAMES, verify_task

runner = CliRunner()


def test_cli_init_rejects_unknown_template(tmp_path):
    res = runner.invoke(app, ["init", "bad_tpl", "--dir", str(tmp_path), "--template", "bogus"])
    assert res.exit_code == 1
    assert "unknown template" in res.output


@requires_metal
@pytest.mark.parametrize("template", TEMPLATE_NAMES)
def test_all_init_templates_verify_and_profile(tmp_path, template):
    name = f"tpl_{template}"
    task_dir = tmp_path / name

    r_init = runner.invoke(app, ["init", name, "--dir", str(tmp_path), "--template", template])
    assert r_init.exit_code == 0, r_init.output
    assert (task_dir / "task.py").is_file()

    r_ver = runner.invoke(app, ["verify", str(task_dir), "--seeds", "2", "--json"])
    assert r_ver.exit_code == 0, r_ver.output
    ver_data = json.loads(r_ver.stdout)
    assert ver_data["passed"] is True
    expected_gates = set(ALL_GATE_NAMES) if template == "vjp" else set(GATE_NAMES)
    assert set(ver_data["summary"]) == expected_gates
    assert all(status == "pass" for status in ver_data["summary"].values())

    r_prof = runner.invoke(
        app,
        [
            "profile",
            str(task_dir),
            "--workload",
            "small",
            "--iters",
            "4",
            "--warmup",
            "1",
            "--no-cold",
            "--impl",
            "baseline",
            "--impl",
            "candidate",
            "--json",
        ],
    )
    assert r_prof.exit_code == 0, r_prof.output
    prof_data = json.loads(r_prof.stdout)
    assert prof_data["task"] == name
    assert "candidate" in prof_data["workloads"][0]["impls"]
    assert "error" not in prof_data["workloads"][0]["impls"]["candidate"]


@requires_metal
def test_gate_vjp_grad_catches_sabotaged_backward_kernel(tmp_path):
    """A corrupted backward Metal VJP passes all 5 forward gates and fails Gate 6 (`vjp_grad`)."""
    name = "broken_vjp"
    task_dir = tmp_path / name
    r_init = runner.invoke(app, ["init", name, "--dir", str(tmp_path), "--template", "vjp"])
    assert r_init.exit_code == 0, r_init.output

    task_py = task_dir / "task.py"
    src = task_py.read_text()
    # Drop the chain-rule correction term `silu * (1.0f - sig)` from d/dx silu(x)
    assert "float dsilu = sig + silu * (1.0f - sig);" in src
    task_py.write_text(src.replace("float dsilu = sig + silu * (1.0f - sig);", "float dsilu = sig;"))

    task = load_task(task_dir)
    fwd_only = verify_task(task, seeds=(0, 1), gates=GATE_NAMES)
    assert fwd_only.passed is True

    full_report = verify_task(task, seeds=(0, 1))
    assert full_report.passed is False
    summary = {g.gate: g.passed for g in full_report.gates}
    for fg in GATE_NAMES:
        assert summary[fg] is True
    assert summary["vjp_grad"] is False


@requires_metal
def test_cli_verify_check_grad_flag(tmp_path):
    """`--check-grad` runs Gate 6 on baseline (passes) and fails on an opaque non-custom Metal kernel."""
    task_dir = tmp_path / "plain_elem"
    runner.invoke(app, ["init", "plain_elem", "--dir", str(tmp_path), "--template", "elementwise"])

    # Stock MLX baseline is differentiable under --check-grad
    r_base = runner.invoke(app, ["verify", str(task_dir), "--fn", "baseline", "--seeds", "1", "--check-grad", "--json"])
    assert r_base.exit_code == 0, r_base.output
    base_data = json.loads(r_base.stdout)
    assert base_data["summary"]["vjp_grad"] == "pass"

    # Raw mx.fast.metal_kernel without @mx.custom_function + .vjp cannot differentiate
    r_cand = runner.invoke(app, ["verify", str(task_dir), "--fn", "candidate", "--seeds", "1", "--check-grad", "--json"])
    assert r_cand.exit_code == 1
    cand_data = json.loads(r_cand.stdout)
    assert cand_data["summary"]["vjp_grad"] == "fail"
