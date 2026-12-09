"""General-purpose autonomous Metal kernel search loop (`mlx-kda optimize`).

Proposes candidate implementations (via offline AST-to-MSL synthesis, local `mlx-lm`,
or Gemini / Anthropic / OpenAI APIs), runs all 5 or 6 anti-reward-hacking verification
gates, benchmarks DRAM-cold latency under `gpu_benchmark_lock()`, logs every attempt to
`candidates.jsonl`, and promotes only verified speedups to `best_candidate.py`.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib.util
import inspect
import json
import math
import os
import re
import textwrap
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Sequence

from mlx_kda.contract import KernelTask
from mlx_kda.harness import load_task, profile_task
from mlx_kda.verify import ALL_GATE_NAMES, GATE_NAMES, verify_task

BACKEND_NAMES = ("auto", "heuristic", "mlx-lm", "gemini", "anthropic", "openai")

_DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-pro",
    "anthropic": "claude-sonnet-4-5",
    "openai": "gpt-4.1",
    "mlx-lm": "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit",
}

_MSL_SAFE_HEADER = """
inline float kda_sigmoid(float x) {
    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}
inline float kda_silu(float x) {
    return x * kda_sigmoid(x);
}
inline float kda_gelu_approx(float x) {
    float inner = 0.7978845608f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + metal::precise::tanh(inner));
}
inline float kda_relu(float x) {
    return metal::max(x, 0.0f);
}
"""


def resolve_backend(backend: str) -> str:
    if backend != "auto":
        if backend not in BACKEND_NAMES:
            raise ValueError(f"unknown backend {backend!r}; choose from {BACKEND_NAMES}")
        return backend
    if os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return "heuristic"


# ---------------------------------------------------------------------------
# Offline AST -> Fused Metal Shader Synthesizer (`heuristic` backend)
# ---------------------------------------------------------------------------


class _UnsupportedAST(Exception):
    pass


class _ElementwiseMSLCompiler(ast.NodeVisitor):
    """Translate pure Python/MLX elementwise function bodies into safe FP32 MSL expressions."""

    def __init__(self, array_args: set[str], scalar_args: set[str], index_var: str = "idx") -> None:
        self.array_args = array_args
        self.scalar_args = scalar_args
        self.index_var = index_var
        self.local_vars: set[str] = set()

    def compile_fn(self, src: str) -> tuple[list[str], str]:
        tree = ast.parse(textwrap.dedent(src))
        fn_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        if not fn_defs:
            raise _UnsupportedAST("no FunctionDef found")
        fn = fn_defs[-1]
        stmts: list[str] = []
        ret_expr: str | None = None
        for node in fn.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue  # docstring
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                vname = node.targets[0].id
                if vname in self.array_args or vname in self.scalar_args:
                    raise _UnsupportedAST("shadowing input argument not supported")
                expr = self.visit(node.value)
                decl = "" if vname in self.local_vars else "float "
                self.local_vars.add(vname)
                stmts.append(f"{decl}{vname} = {expr};")
            elif isinstance(node, ast.Return) and node.value is not None:
                ret_expr = self.visit(node.value)
                break
            else:
                raise _UnsupportedAST(f"unsupported statement {type(node).__name__}")
        if ret_expr is None:
            raise _UnsupportedAST("function has no return value")
        return stmts, ret_expr

    def visit_Name(self, node: ast.Name) -> str:
        name = node.id
        if name in self.local_vars:
            return name
        if name in self.array_args:
            return f"float({name}[{self.index_var}])"
        if name in self.scalar_args:
            return f"float({name})"
        raise _UnsupportedAST(f"unknown identifier {name!r}")

    def visit_Constant(self, node: ast.Constant) -> str:
        val = node.value
        if isinstance(val, bool):
            return "1.0f" if val else "0.0f"
        if isinstance(val, (int, float)):
            fval = float(val)
            s = repr(fval)
            if "." not in s and "e" not in s and "E" not in s:
                s += ".0"
            return f"{s}f"
        raise _UnsupportedAST(f"unsupported constant {val!r}")

    def visit_UnaryOp(self, node: ast.UnaryOp) -> str:
        operand = self.visit(node.operand)
        if isinstance(node.op, ast.USub):
            return f"(-({operand}))"
        if isinstance(node.op, ast.UAdd):
            return f"(+({operand}))"
        raise _UnsupportedAST(f"unsupported unary op {type(node.op).__name__}")

    def visit_BinOp(self, node: ast.BinOp) -> str:
        lhs = self.visit(node.left)
        if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant):
            exp_val = node.right.value
            if exp_val == 2:
                return f"(({lhs}) * ({lhs}))"
            if exp_val == 3:
                return f"(({lhs}) * ({lhs}) * ({lhs}))"
        rhs = self.visit(node.right)
        if isinstance(node.op, ast.Add):
            return f"(({lhs}) + ({rhs}))"
        if isinstance(node.op, ast.Sub):
            return f"(({lhs}) - ({rhs}))"
        if isinstance(node.op, ast.Mult):
            return f"(({lhs}) * ({rhs}))"
        if isinstance(node.op, ast.Div):
            return f"(({lhs}) / ({rhs}))"
        if isinstance(node.op, ast.Pow):
            return f"metal::pow({lhs}, {rhs})"
        raise _UnsupportedAST(f"unsupported binary op {type(node.op).__name__}")

    def visit_Call(self, node: ast.Call) -> str:
        if node.keywords:
            raise _UnsupportedAST("keyword arguments in call not supported for elementwise synthesis")
        fn_name = self._call_name(node.func)
        args = [self.visit(a) for a in node.args]

        if fn_name.endswith(".astype"):
            if isinstance(node.func, ast.Attribute):
                return self.visit(node.func.value)
        unary_map = {
            "sigmoid": "kda_sigmoid",
            "mx.sigmoid": "kda_sigmoid",
            "nn.sigmoid": "kda_sigmoid",
            "silu": "kda_silu",
            "nn.silu": "kda_silu",
            "gelu": "kda_gelu_approx",
            "nn.gelu": "kda_gelu_approx",
            "gelu_approx": "kda_gelu_approx",
            "nn.gelu_approx": "kda_gelu_approx",
            "relu": "kda_relu",
            "nn.relu": "kda_relu",
            "tanh": "metal::precise::tanh",
            "mx.tanh": "metal::precise::tanh",
            "exp": "metal::exp",
            "mx.exp": "metal::exp",
            "log": "metal::log",
            "mx.log": "metal::log",
            "sqrt": "metal::sqrt",
            "mx.sqrt": "metal::sqrt",
            "rsqrt": "metal::rsqrt",
            "mx.rsqrt": "metal::rsqrt",
            "abs": "metal::abs",
            "mx.abs": "metal::abs",
            "sin": "metal::sin",
            "mx.sin": "metal::sin",
            "cos": "metal::cos",
            "mx.cos": "metal::cos",
        }
        if fn_name in unary_map and len(args) == 1:
            return f"{unary_map[fn_name]}({args[0]})"

        binary_map = {
            "maximum": "metal::max",
            "mx.maximum": "metal::max",
            "minimum": "metal::min",
            "mx.minimum": "metal::min",
        }
        if fn_name in binary_map and len(args) == 2:
            return f"{binary_map[fn_name]}({args[0]}, {args[1]})"

        if fn_name in ("where", "mx.where") and len(args) == 3:
            return f"(({args[0]} != 0.0f) ? ({args[1]}) : ({args[2]}))"

        raise _UnsupportedAST(f"unsupported call {fn_name!r}")

    def generic_visit(self, node: ast.AST) -> str:
        raise _UnsupportedAST(f"unsupported AST node {type(node).__name__}")

    @staticmethod
    def _call_name(func: ast.AST) -> str:
        if isinstance(func, ast.Name):
            return func.id
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            return f"{func.value.id}.{func.attr}"
        if isinstance(func, ast.Attribute):
            return f".{func.attr}"
        return ""


def _extract_task_source_and_args(task: KernelTask) -> tuple[str, list[str], list[str], list[str]]:
    """Return `(source_code, all_arg_names, array_arg_names, scalar_arg_names)` when inspectable."""
    import mlx.core as mx

    meta = task.metadata or {}
    src = meta.get("traced_source") or ""
    if not src:
        try:
            src = textwrap.dedent(inspect.getsource(task.baseline_fn))
        except OSError:
            src = ""

    sample_inputs = task.make_inputs(task.workloads[0].params, 0)
    arg_names = list(meta.get("arg_names") or [])
    if len(arg_names) != len(sample_inputs) and src:
        try:
            tree = ast.parse(src)
            fn_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
            if fn_defs:
                arg_names = [a.arg for a in fn_defs[-1].args.args]
        except SyntaxError:
            pass
    if len(arg_names) != len(sample_inputs):
        arg_names = [f"arg{i}" for i in range(len(sample_inputs))]

    arr_args: list[str] = []
    scalar_args: list[str] = []
    arr_shapes: list[tuple[int, ...]] = []
    for name, val in zip(arg_names, sample_inputs):
        if isinstance(val, mx.array):
            arr_args.append(name)
            arr_shapes.append(tuple(int(d) for d in val.shape))
        else:
            scalar_args.append(name)

    # Elementwise fusion requires at least 1 array input and matching shapes across array inputs
    if not arr_args or len(set(arr_shapes)) > 1:
        return src, arg_names, [], scalar_args
    return src, arg_names, arr_args, scalar_args


def _synthesize_heuristic_candidates(task: KernelTask, max_rounds: int) -> list[tuple[str, str]]:
    """Return up to `max_rounds` `(strategy_name, candidate_python_code)` proposals offline."""
    proposals: list[tuple[str, str]] = []
    src, all_args, arr_args, scalar_args = _extract_task_source_and_args(task)
    ident = "".join(c if c.isalnum() else "_" for c in task.name)

    # Attempt AST-to-MSL fused Metal kernel synthesis for non-grad elementwise functions
    if src and arr_args and not task.supports_grad:
        try:
            comp1 = _ElementwiseMSLCompiler(set(arr_args), set(scalar_args), index_var="i")
            stmts1, ret1 = comp1.compile_fn(src)
            body_lines_1 = ["    uint i = thread_position_in_grid.x;"]
            body_lines_1.extend(f"    {s}" for s in stmts1)
            body_lines_1.append(f"    out[i] = T({ret1});")
            msl_1 = "\n".join(body_lines_1)
            proposals.append(
                (
                    "fused_metal_scalar",
                    _render_elementwise_metal_candidate(
                        ident=f"{ident}_fused_1x",
                        all_args=all_args,
                        arr_args=arr_args,
                        msl_body=msl_1,
                        items_per_thread=1,
                    ),
                )
            )

            comp4 = _ElementwiseMSLCompiler(set(arr_args), set(scalar_args), index_var="idx")
            stmts4, ret4 = comp4.compile_fn(src)
            inner_4 = "\n".join([f"        {s}" for s in stmts4] + [f"        out[idx] = T({ret4});"])
            msl_4 = (
                "    uint base = thread_position_in_grid.x * 4u;\n"
                "    uint total = uint(_n_elems);\n"
                "    #pragma unroll\n"
                "    for (uint k = 0u; k < 4u; ++k) {\n"
                "        uint idx = base + k;\n"
                "        if (idx < total) {\n"
                f"{inner_4}\n"
                "        }\n"
                "    }"
            )
            proposals.append(
                (
                    "fused_metal_coarsened_4x",
                    _render_elementwise_metal_candidate(
                        ident=f"{ident}_fused_4x",
                        all_args=all_args,
                        arr_args=arr_args,
                        msl_body=msl_4,
                        items_per_thread=4,
                    ),
                )
            )
        except _UnsupportedAST:
            pass

    # Graph-compiled MLX candidate (works across arbitrary shapes, reductions, and autograd VJPs)
    if src and ("def " in src):
        fn_match = re.search(r"def\s+([A-Za-z_]\w*)\s*\(", src)
        if fn_match:
            orig_fn_name = fn_match.group(1)
            compiled_code = "\n".join(
                [
                    "from __future__ import annotations",
                    "import mlx.core as mx",
                    "import mlx.nn as nn",
                    "",
                    src.rstrip(),
                    "",
                    f"_COMPILED = mx.compile({orig_fn_name})",
                    "",
                    "def candidate_fn(*args):",
                    "    return _COMPILED(*args)",
                    "",
                ]
            )
            proposals.append(("mx_compile_fusion", compiled_code))

    # Shapeless graph-compiled fallback when dynamic leading dimensions appear
    if src and ("def " in src) and len(proposals) < max_rounds:
        fn_match = re.search(r"def\s+([A-Za-z_]\w*)\s*\(", src)
        if fn_match:
            orig_fn_name = fn_match.group(1)
            shapeless_code = "\n".join(
                [
                    "from __future__ import annotations",
                    "import mlx.core as mx",
                    "import mlx.nn as nn",
                    "",
                    src.rstrip(),
                    "",
                    f"_COMPILED_SHAPELESS = mx.compile({orig_fn_name}, shapeless=True)",
                    "",
                    "def candidate_fn(*args):",
                    "    return _COMPILED_SHAPELESS(*args)",
                    "",
                ]
            )
            proposals.append(("mx_compile_shapeless", shapeless_code))

    return proposals[:max_rounds]


def _render_elementwise_metal_candidate(
    *,
    ident: str,
    all_args: list[str],
    arr_args: list[str],
    msl_body: str,
    items_per_thread: int,
) -> str:
    sig_args = ", ".join(all_args)
    first_arr = arr_args[0]
    input_names = list(all_args) + (["_n_elems"] if items_per_thread > 1 else [])
    inputs_expr = ", ".join(all_args + ([f"{first_arr}.size"] if items_per_thread > 1 else []))
    grid_expr = f"(({first_arr}.size + {items_per_thread - 1}) // {items_per_thread})" if items_per_thread > 1 else f"{first_arr}.size"

    return f'''"""Auto-synthesized fused Metal candidate (`{ident}`)."""

from __future__ import annotations

import mlx.core as mx
from mlx_kda.contract import DispatchConfig

THREADGROUP = 256

HEADER = """{_MSL_SAFE_HEADER}"""

SOURCE = """
{msl_body}
"""

_KERNEL = None


def _get_kernel():
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = mx.fast.metal_kernel(
            name={ident!r},
            input_names={input_names!r},
            output_names=["out"],
            header=HEADER,
            source=SOURCE,
        )
    return _KERNEL


def candidate_fn({sig_args}):
    n_threads = max(1, {grid_expr})
    tg = min(THREADGROUP, n_threads)
    (out,) = _get_kernel()(
        inputs=[{inputs_expr}],
        template=[("T", {first_arr}.dtype)],
        grid=(n_threads, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[{first_arr}.shape],
        output_dtypes=[{first_arr}.dtype],
    )
    return out


def candidate_dispatch(params):
    shapes = params.get("shapes")
    n_elems = 1
    if shapes and shapes[0]:
        for d in shapes[0]:
            n_elems *= int(d)
    elif "n" in params:
        n_elems = int(params["n"])
    n_threads = max(1, (n_elems + {items_per_thread - 1}) // {items_per_thread})
    return DispatchConfig(
        kernel_name={ident!r},
        msl_header=HEADER,
        msl_source=SOURCE,
        grid=(n_threads, 1, 1),
        threadgroup=(min(THREADGROUP, n_threads), 1, 1),
    )
'''


# ---------------------------------------------------------------------------
# LLM Prompting & Provider Transports (`mlx-lm`, `gemini`, `anthropic`, `openai`)
# ---------------------------------------------------------------------------


def _build_llm_prompt(
    task: KernelTask,
    baseline_profile: dict[str, Any],
    feedback_history: Sequence[str],
    round_idx: int,
) -> str:
    src, _, _, _ = _extract_task_source_and_args(task)
    hw = baseline_profile.get("hardware", {})
    wl_summaries = []
    for wl in baseline_profile.get("workloads", []):
        base_entry = (wl.get("impls") or {}).get("baseline", {})
        warm_us = (base_entry.get("warm") or {}).get("median_us")
        cold_us = (base_entry.get("cold") or {}).get("median_us")
        tags = base_entry.get("tags") or []
        wl_summaries.append(
            f"- workload={wl['name']} holdout={wl.get('is_holdout')}: warm={warm_us} us, cold={cold_us} us, tags={tags}"
        )
    grad_rule = (
        "CRITICAL: `task.supports_grad` is True. Wrap the forward Metal kernel in `@mx.custom_function` "
        "and define a `.vjp` backward Metal kernel so Gate 6 (`vjp_grad`) passes."
        if task.supports_grad
        else "Forward-only task (`supports_grad=False`); pass all 5 forward gates."
    )
    feedback_block = (
        "\n\nPrevious attempt failures to fix:\n" + "\n".join(f"- {item}" for item in feedback_history[-3:])
        if feedback_history
        else ""
    )
    return textwrap.dedent(
        f"""\
        You are optimizing an Apple Silicon MLX kernel task (`{task.name}`, round {round_idx}).
        Hardware: {hw.get('name')} ({hw.get('peak_dram_gbps')} GB/s DRAM, {hw.get('peak_fp32_tflops')} TFLOP/s FP32).

        Baseline profile:
        {chr(10).join(wl_summaries)}

        Original baseline Python source:
        ```python
        {src or '# inspect task workloads and baseline signature'}
        ```

        Requirements:
        1. Return ONLY a self-contained Python module inside one ```python ... ``` block defining `candidate_fn(*args)` (and optionally `candidate_dispatch(params)` returning `mlx_kda.contract.DispatchConfig`).
        2. Use `mx.fast.metal_kernel` (or fused MLX primitives) cached at module scope. Accumulate intermediate math in `float` and cast back on store.
        3. Never `return` early before `simd_*` collectives or `threadgroup_barrier`. Always bounds-check ragged holdout shapes.
        4. Keep `math_mode="safe"` when inputs can contain `-inf` or `NaN` (Gate 4 checks special values; Gate 2 checks strided views; Gate 3 checks NaN canary guard pages; Gate 5 checks bitwise determinism).
        5. {grad_rule}{feedback_block}
        """
    )


def _extract_python_code(raw_text: str) -> str:
    fenced = re.findall(r"```(?:python)?\s*\n(.*?)```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced[-1].strip() + "\n"
    return raw_text.strip() + "\n"


def _call_llm_backend(backend: str, model: str, prompt: str) -> str:
    if backend == "mlx-lm":
        import mlx_lm

        loaded = _MLX_LM_CACHE.get(model)
        if loaded is None:
            loaded = mlx_lm.load(model)
            _MLX_LM_CACHE[model] = loaded
        mdl, tok = loaded
        if hasattr(tok, "apply_chat_template"):
            formatted = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            formatted = prompt
        resp = mlx_lm.generate(mdl, tok, prompt=formatted, max_tokens=2048, verbose=False)
        return _extract_python_code(resp)

    if backend == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2},
        }
        data = _http_json(url, payload, headers={"Content-Type": "application/json"})
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return _extract_python_code(text)

    if backend == "anthropic":
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        url = "https://api.anthropic.com/v1/messages"
        payload = {
            "model": model,
            "max_tokens": 4096,
            "temperature": 0.2,
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        data = _http_json(url, payload, headers=headers)
        text = "".join(block.get("text", "") for block in data.get("content", []))
        return _extract_python_code(text)

    if backend == "openai":
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        url = f"{base_url}/chat/completions"
        payload = {
            "model": model,
            "temperature": 0.2,
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        data = _http_json(url, payload, headers=headers)
        text = data["choices"][0]["message"]["content"]
        return _extract_python_code(text)

    raise ValueError(f"unsupported LLM backend {backend!r}")


_MLX_LM_CACHE: dict[str, Any] = {}


def _http_json(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} from proposer API: {detail}") from exc


# ---------------------------------------------------------------------------
# Candidate Verification, Profiling, and Promotion Loop
# ---------------------------------------------------------------------------

_FORBIDDEN_PATTERNS = (
    r"\bsubprocess\b",
    r"\bos\.system\b",
    r"\bshutil\.rmtree\b",
    r"\breference_fn\s*=",
)


def _validate_candidate_source(code: str) -> None:
    for pat in _FORBIDDEN_PATTERNS:
        if re.search(pat, code):
            raise ValueError(f"candidate code rejected by safety policy (matched {pat!r})")
    tree = ast.parse(code)
    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assigned = {
        t.id
        for n in tree.body
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    if "candidate_fn" not in (defined | assigned):
        raise ValueError("candidate module must define `candidate_fn`")


def _load_candidate_module(cand_path: Path) -> tuple[Callable[..., Any], Callable[..., Any] | None]:
    mod_name = f"_kda_cand_{cand_path.stem}_{abs(hash(str(cand_path)))}"
    spec = importlib.util.spec_from_file_location(mod_name, cand_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import candidate module {cand_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cand_fn = getattr(mod, "candidate_fn", None)
    if not callable(cand_fn):
        raise TypeError(f"`candidate_fn` in {cand_path} is not callable")
    cand_disp = getattr(mod, "candidate_dispatch", None)
    return cand_fn, cand_disp if callable(cand_disp) else None


def _geomean_latency_us(profile_res: dict[str, Any], impl: str, *, prefer_cold: bool) -> float:
    latencies: list[float] = []
    for wl in profile_res.get("workloads", []):
        if wl.get("is_holdout") and len(profile_res.get("workloads", [])) > 1:
            continue
        entry = (wl.get("impls") or {}).get(impl) or {}
        if "error" in entry:
            return math.inf
        bucket = (entry.get("cold") if prefer_cold else None) or entry.get("warm") or {}
        med = bucket.get("median_us")
        if med is not None and med > 0:
            latencies.append(float(med))
    if not latencies:
        return math.inf
    return math.exp(sum(math.log(x) for x in latencies) / len(latencies))


def optimize_task(
    task_dir: str | Path,
    *,
    backend: str = "auto",
    model: str | None = None,
    rounds: int = 3,
    iters: int = 30,
    warmup: int = 5,
    cold: bool = True,
    seeds: Sequence[int] = (0, 1),
    proposer_fn: Callable[[int, KernelTask, dict[str, Any], list[str]], tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Run the verify-and-profile optimization loop on `task_dir` and promote verified wins."""
    resolved_dir = Path(task_dir)
    if resolved_dir.is_file():
        resolved_dir = resolved_dir.parent
    task = load_task(resolved_dir)
    chosen_backend = "custom" if proposer_fn is not None else resolve_backend(backend)
    chosen_model = model or os.environ.get("MLX_KDA_MODEL") or _DEFAULT_MODELS.get(chosen_backend, "")

    baseline_prof = profile_task(
        task,
        impls=("baseline",),
        iters=iters,
        warmup=warmup,
        cold=cold,
        measure_strided=False,
    )
    baseline_us = _geomean_latency_us(baseline_prof, "baseline", prefer_cold=cold)
    best_us = baseline_us
    best_round: int | None = None
    best_strategy: str | None = None

    cands_dir = resolved_dir / "candidates"
    cands_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = resolved_dir / "candidates.jsonl"
    best_path = resolved_dir / "best_candidate.py"

    heuristic_queue = (
        _synthesize_heuristic_candidates(task, max_rounds=rounds) if chosen_backend == "heuristic" else []
    )
    effective_rounds = len(heuristic_queue) if chosen_backend == "heuristic" else rounds

    feedback_history: list[str] = []
    history_records: list[dict[str, Any]] = []
    gate_list = ALL_GATE_NAMES if task.supports_grad else GATE_NAMES

    for r_idx in range(1, effective_rounds + 1):
        t0 = time.time()
        cand_file = cands_dir / f"round_{r_idx:02d}.py"
        record: dict[str, Any] = {
            "round": r_idx,
            "task": task.name,
            "backend": chosen_backend,
            "model": chosen_model or None,
            "baseline_geomean_us": baseline_us,
            "timing_mode": "cold" if cold else "warm",
        }
        try:
            if proposer_fn is not None:
                strategy, code = proposer_fn(r_idx, task, baseline_prof, list(feedback_history))
            elif chosen_backend == "heuristic":
                strategy, code = heuristic_queue[r_idx - 1]
            else:
                strategy = f"{chosen_backend}:{chosen_model}"
                prompt = _build_llm_prompt(task, baseline_prof, feedback_history, r_idx)
                code = _call_llm_backend(chosen_backend, chosen_model, prompt)

            record["strategy"] = strategy
            cand_file.write_text(code)
            _validate_candidate_source(code)
            cand_fn, cand_disp = _load_candidate_module(cand_file)
        except Exception as exc:  # noqa: BLE001
            err_msg = f"{type(exc).__name__}: {exc}"
            record.update(status="rejected_compile", accepted=False, error=err_msg, elapsed_s=round(time.time() - t0, 3))
            feedback_history.append(f"Round {r_idx} failed to load/compile: {err_msg}")
            _append_jsonl(ledger_path, record)
            history_records.append(record)
            continue

        cand_task = dataclasses.replace(task, candidate_fn=cand_fn, candidate_dispatch=cand_disp)
        ver_report = verify_task(cand_task, seeds=seeds, gates=gate_list)
        ver_summary = {g.gate: ("skip" if g.skipped else ("pass" if g.passed else "fail")) for g in ver_report.gates}
        record["verify_passed"] = ver_report.passed
        record["verify_summary"] = ver_summary

        if not ver_report.passed:
            failed_msgs = [f"{g.gate}: {g.message}" for g in ver_report.gates if not g.passed and not g.skipped]
            reason = "; ".join(failed_msgs)
            record.update(
                status="rejected_verify",
                accepted=False,
                error=reason,
                elapsed_s=round(time.time() - t0, 3),
            )
            feedback_history.append(f"Round {r_idx} failed verification ({reason})")
            _append_jsonl(ledger_path, record)
            history_records.append(record)
            continue

        cand_prof = profile_task(
            cand_task,
            impls=("candidate",),
            iters=iters,
            warmup=warmup,
            cold=cold,
            measure_strided=False,
        )
        cand_us = _geomean_latency_us(cand_prof, "candidate", prefer_cold=cold)
        speedup = (baseline_us / cand_us) if (cand_us > 0 and math.isfinite(cand_us)) else 0.0
        improved = cand_us < best_us
        if improved:
            best_us = cand_us
            best_round = r_idx
            best_strategy = strategy
            best_path.write_text(cand_file.read_text())

        record.update(
            status="promoted" if improved else "verified_slower",
            accepted=improved,
            candidate_geomean_us=cand_us,
            speedup_vs_baseline=round(speedup, 4),
            elapsed_s=round(time.time() - t0, 3),
        )
        feedback_history.append(
            f"Round {r_idx} ({strategy}) passed all gates at {cand_us:.2f} us ({speedup:.2f}x vs baseline)."
        )
        _append_jsonl(ledger_path, record)
        history_records.append(record)

    best_speedup = (baseline_us / best_us) if (best_us > 0 and math.isfinite(best_us)) else 1.0
    return {
        "task": task.name,
        "task_dir": str(resolved_dir),
        "backend": chosen_backend,
        "model": chosen_model or None,
        "timing_mode": "cold" if cold else "warm",
        "gates_checked": list(gate_list),
        "baseline_geomean_us": baseline_us,
        "best_geomean_us": best_us,
        "best_speedup": round(best_speedup, 4),
        "promoted": best_round is not None,
        "best_round": best_round,
        "best_strategy": best_strategy,
        "best_candidate_path": str(best_path) if best_round is not None else None,
        "ledger_path": str(ledger_path),
        "rounds": history_records,
    }


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, default=str) + "\n")
