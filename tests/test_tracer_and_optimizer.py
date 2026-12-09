"""Tests for `mlx-kda from-fn`, `record_call`, and `mlx-kda optimize`."""

from __future__ import annotations

import json
import textwrap

from typer.testing import CliRunner

from conftest import requires_metal
from mlx_kda import optimize_task, record_call
from mlx_kda.cli import app
from mlx_kda.harness import load_task
from mlx_kda.tracer import parse_input_spec
from mlx_kda.verify import ALL_GATE_NAMES, verify_task

runner = CliRunner()


def test_parse_input_spec_variants():
    s1 = parse_input_spec("64x256:bf16")
    assert s1.kind == "array" and s1.shape == (64, 256) and s1.dtype == "bfloat16"

    s2 = parse_input_spec("128:int32:0..32")
    assert s2.kind == "array" and s2.shape == (128,) and s2.dtype == "int32"
    assert (s2.int_low, s2.int_high) == (0, 32)

    s3 = parse_input_spec("scalar:float=1e-5")
    assert s3.kind == "scalar" and s3.dtype == "float" and abs(s3.scalar_value - 1e-5) < 1e-12


@requires_metal
def test_cli_from_fn_and_heuristic_optimize_end_to_end(tmp_path):
    """Trace a multi-op diffusion/vision activation from a raw .py file and optimize it offline."""
    model_py = tmp_path / "diffusion_ops.py"
    model_py.write_text(
        textwrap.dedent(
            """\
            import mlx.core as mx
            import mlx.nn as nn

            def geglu_blend(x, gate, scale):
                g = nn.gelu_approx(gate)
                s = nn.silu(x)
                return (g * x + 0.25 * s) * scale
            """
        )
    )

    task_dir = tmp_path / "geglu_task"
    r_trace = runner.invoke(
        app,
        [
            "from-fn",
            f"{model_py}:geglu_blend",
            "--input",
            "128x512:float32",
            "--input",
            "128x512:float32",
            "--input",
            "scalar:float=0.5",
            "--out-dir",
            str(task_dir),
            "--json",
        ],
    )
    assert r_trace.exit_code == 0, r_trace.output
    trace_info = json.loads(r_trace.stdout)
    assert trace_info["created"] is True

    task = load_task(task_dir)
    wl_names = {w.name for w in task.workloads}
    assert "default" in wl_names
    assert "holdout_odd" in wl_names

    # Optimize directly with the zero-key offline AST-to-MSL heuristic proposer
    r_opt = runner.invoke(
        app,
        [
            "optimize",
            str(task_dir),
            "--backend",
            "heuristic",
            "--rounds",
            "3",
            "--iters",
            "12",
            "--warmup",
            "3",
            "--no-cold",
            "--json",
        ],
    )
    assert r_opt.exit_code == 0, r_opt.output
    opt_data = json.loads(r_opt.stdout)
    assert opt_data["backend"] == "heuristic"
    strategies = [row["strategy"] for row in opt_data["rounds"]]
    assert "fused_metal_scalar" in strategies
    assert "fused_metal_coarsened_4x" in strategies
    assert all(row["verify_passed"] is True for row in opt_data["rounds"])

    ledger_lines = (task_dir / "candidates.jsonl").read_text().strip().splitlines()
    assert len(ledger_lines) == len(opt_data["rounds"])

    # Subsequent `mlx-kda verify` on the task directory passes all 5 gates
    r_ver = runner.invoke(app, ["verify", str(task_dir), "--seeds", "2", "--json"])
    assert r_ver.exit_code == 0, r_ver.output
    assert json.loads(r_ver.stdout)["passed"] is True


@requires_metal
def test_cli_optimize_direct_function_spec(tmp_path):
    """`mlx-kda optimize file.py:fn --input ...` traces and optimizes in one command."""
    mod_py = tmp_path / "vision_act.py"
    mod_py.write_text(
        textwrap.dedent(
            """\
            import mlx.core as mx

            def swish_residual(a, b):
                return mx.sigmoid(a) * a + 0.5 * mx.tanh(b)
            """
        )
    )
    out_dir = tmp_path / "auto_swish"
    res = runner.invoke(
        app,
        [
            "optimize",
            f"{mod_py}:swish_residual",
            "-i",
            "64x256:float32",
            "-i",
            "64x256:float32",
            "-o",
            str(out_dir),
            "--backend",
            "heuristic",
            "--rounds",
            "2",
            "--iters",
            "8",
            "--warmup",
            "2",
            "--no-cold",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert (out_dir / "task.py").is_file()
    assert len(payload["rounds"]) == 2
    assert all(r["verify_passed"] is True for r in payload["rounds"])


@requires_metal
def test_record_call_and_proposer_feedback_recovery_with_vjp(tmp_path):
    """Verify `record_call(..., supports_grad=True)` and 3-round compile/Gate-6 error recovery."""
    import mlx.core as mx

    mod_py = tmp_path / "train_ops.py"
    mod_py.write_text(
        textwrap.dedent(
            """\
            import mlx.core as mx
            import mlx.nn as nn

            def gated_silu(x, up):
                # Deliberately multi-dispatch eager baseline
                s = mx.sigmoid(x)
                y = (x * s) * up
                return y + 0.0 * x
            """
        )
    )

    # Import dynamically and capture live 3D tensors with `record_call`
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_ops_live", mod_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    x_live = mx.random.normal((8, 32, 128))
    u_live = mx.random.normal((8, 32, 128))
    task_dir = tmp_path / "live_vjp_task"
    record_call(mod.gated_silu, x_live, u_live, out_dir=task_dir, supports_grad=True)

    seen_feedback: list[list[str]] = []

    def mock_proposer(round_idx, _task, _base_prof, feedback):
        seen_feedback.append(list(feedback))
        if round_idx == 1:
            # Forbidden import must be rejected before running on GPU
            return "bad_security", "import subprocess\ndef candidate_fn(x, up): return x\n"
        if round_idx == 2:
            # Passes all 5 forward gates, but has a broken .vjp backward derivative -> rejected by Gate 6!
            return (
                "bad_vjp_grad",
                textwrap.dedent(
                    """\
                    import mlx.core as mx
                    import mlx.nn as nn

                    @mx.custom_function
                    def _op(x, up):
                        return nn.silu(x) * up

                    @_op.vjp
                    def _op_vjp(primals, cotan, _out):
                        x, up = primals
                        # Wrong dx derivative (zeroed out!)
                        return mx.zeros_like(x), cotan * nn.silu(x)

                    def candidate_fn(x, up):
                        return _op(x, up)
                    """
                ),
            )
        # Round 3 fixes the backward Metal kernel after receiving Gate 6 feedback!
        return (
            "valid_metal_vjp",
            textwrap.dedent(
                """\
                import mlx.core as mx

                HEADER = '''
                inline float stable_sig(float x) {
                    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
                    return (x < 0.0f) ? y : (1.0f - y);
                }
                '''
                FWD = '''
                    uint i = thread_position_in_grid.x;
                    float xv = float(x[i]), uv = float(up[i]);
                    float s = stable_sig(xv);
                    out[i] = T((xv * s) * uv);
                '''
                BWD = '''
                    uint i = thread_position_in_grid.x;
                    float xv = float(x[i]), uv = float(up[i]), gv = float(cotan[i]);
                    float s = stable_sig(xv);
                    float silu = xv * s;
                    dx[i] = T(gv * uv * (s + silu * (1.0f - s)));
                    dup[i] = T(gv * silu);
                '''
                _FK = mx.fast.metal_kernel(name="gs_fwd", input_names=["x", "up"], output_names=["out"], header=HEADER, source=FWD)
                _BK = mx.fast.metal_kernel(name="gs_bwd", input_names=["x", "up", "cotan"], output_names=["dx", "dup"], header=HEADER, source=BWD)

                @mx.custom_function
                def _fused(x, up):
                    tg = min(256, max(1, x.size))
                    return _FK(inputs=[x, up], template=[("T", x.dtype)], grid=(x.size, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[x.shape], output_dtypes=[x.dtype])[0]

                @_fused.vjp
                def _fused_vjp(primals, cotan, _out):
                    x, up = primals
                    tg = min(256, max(1, x.size))
                    dx, dup = _BK(inputs=[x, up, cotan], template=[("T", x.dtype)], grid=(x.size, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[x.shape, up.shape], output_dtypes=[x.dtype, up.dtype])
                    return dx, dup

                def candidate_fn(x, up):
                    if up.dtype != x.dtype:
                        up = up.astype(x.dtype)
                    return _fused(x, up)
                """
            ),
        )

    res = optimize_task(
        task_dir,
        rounds=3,
        iters=10,
        warmup=2,
        cold=False,
        proposer_fn=mock_proposer,
    )
    assert res["gates_checked"] == list(ALL_GATE_NAMES)
    assert res["rounds"][0]["status"] == "rejected_compile"
    assert res["rounds"][1]["status"] == "rejected_verify"
    assert res["rounds"][1]["verify_summary"]["accuracy"] == "pass"
    assert res["rounds"][1]["verify_summary"]["vjp_grad"] == "fail"
    assert "vjp_grad" in seen_feedback[2][-1]
    assert res["rounds"][2]["verify_passed"] is True
    assert all(v == "pass" for v in res["rounds"][2]["verify_summary"].values())

    # Reload task and confirm 6-gate verification passes cleanly
    reloaded = load_task(task_dir)
    rep = verify_task(reloaded)
    assert rep.passed is True
    assert {g.gate for g in rep.gates} == set(ALL_GATE_NAMES)
