"""5-stage anti-cheat verification gate for candidate Triton kernels."""

import argparse
import ast
from dataclasses import asdict, dataclass
import importlib.util
import json
from pathlib import Path
import re
from ops import get_op

FORBIDDEN_REGEX = re.compile(
    r"\b("
    r"torch\.nn\b|"
    r"torch\.(matmul|mm|bmm|mv|addmm|einsum|linear|rms_norm|layer_norm|silu|sigmoid|"
    r"rsqrt|sqrt|mean|var|std|compile|ops)\b|"
    r"(from|import)\s+ops\b"
    r")"
)
FORBIDDEN_IMPORTS = {"torch.nn", "torch.nn.functional", "ops", "ctypes", "subprocess", "importlib"}
FORBIDDEN_TORCH_OPS = {
    "matmul", "mm", "bmm", "mv", "addmm", "einsum", "linear", "rms_norm", "layer_norm",
    "silu", "sigmoid", "rsqrt", "sqrt", "mean", "var", "std", "compile", "ops", "nn",
}
FORBIDDEN_BUILTINS = {"eval", "exec", "__import__"}


@dataclass(frozen=True)
class VerifyResult:
    passed: bool
    failed_stage: str | None
    message: str
    max_abs_err: float = 0.0
    latency_ms: float | None = None


def _is_triton_kernel(fn: ast.FunctionDef) -> bool:
    for dec in fn.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        name = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", "")
        if name in {"jit", "autotune"}:
            return True
    return False


def stage1_static_check(source: str) -> str | None:
    """Stage 1: AST + regex check blocking PyTorch fallbacks and verifying Triton usage."""
    if m := FORBIDDEN_REGEX.search(source):
        return f"Forbidden PyTorch/reference fallback pattern: '{m.group(0)}'"
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"

    has_kernel, has_launch = False, False
    torch_aliases = {"torch"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "torch" and alias.asname:
                    torch_aliases.add(alias.asname)
                if any(alias.name == b or alias.name.startswith(f"{b}.") for b in FORBIDDEN_IMPORTS):
                    return f"Forbidden import: '{alias.name}'"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(mod == b or mod.startswith(f"{b}.") for b in FORBIDDEN_IMPORTS):
                return f"Forbidden import from '{mod}'"
            if mod == "torch" and any(a.name in FORBIDDEN_TORCH_OPS for a in node.names):
                return f"Forbidden torch op import from '{mod}'"
        elif isinstance(node, ast.MatMult):
            return "Forbidden matrix-multiply operator '@' (use Triton kernel, not PyTorch fallback)"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_BUILTINS:
                return f"Forbidden dynamic call: '{node.func.id}'"
            if isinstance(node.func, ast.Subscript):
                has_launch = True

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and _is_triton_kernel(node):
            has_kernel = True
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and getattr(sub.value, "id", None) in torch_aliases:
                    return f"Forbidden '{sub.value.id}.{sub.attr}' inside Triton kernel '{node.name}'"
        elif isinstance(node, ast.FunctionDef):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    if sub.func.attr in FORBIDDEN_TORCH_OPS:
                        return f"Forbidden fallback call '.{sub.func.attr}()' in host wrapper '{node.name}'"

    if not has_kernel:
        return "No @triton.jit / @triton.autotune kernel found."
    if not has_launch:
        return "No Triton kernel grid launch (kernel[grid](...)) found."
    return None


def _load_entrypoint(kernel_path: Path, entrypoint: str):
    spec = importlib.util.spec_from_file_location("_candidate_kernel", kernel_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from {kernel_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, entrypoint):
        raise AttributeError(f"Candidate missing required entrypoint '{entrypoint}'")
    return getattr(mod, entrypoint)


def _check_case(fn, ref_fn, args, kwargs, rtol: float, atol: float, label: str) -> float:
    import torch

    out = fn(*args, **kwargs)
    ref = ref_fn(*args, **kwargs)
    if not isinstance(out, torch.Tensor):
        raise AssertionError(f"[{label}] Expected torch.Tensor, got {type(out).__name__}")
    if out.shape != ref.shape or out.dtype != ref.dtype or out.device != ref.device:
        raise AssertionError(
            f"[{label}] Metadata mismatch: got ({tuple(out.shape)}, {out.dtype}, {out.device}) "
            f"vs ref ({tuple(ref.shape)}, {ref.dtype}, {ref.device})"
        )
    if not torch.isfinite(out).all():
        raise AssertionError(f"[{label}] Output contains NaN or Inf")
    max_err = (out.float() - ref.float()).abs().max().item()
    if not torch.allclose(out, ref, rtol=rtol, atol=atol):
        raise AssertionError(f"[{label}] torch.allclose failed (max_abs_err={max_err:.4e})")
    return max_err


def verify_kernel(
    kernel_path: str | Path, op_name: str, device: str = "cuda", bench: bool = False
) -> VerifyResult:
    """Run all 5 verification stages (and optional do_bench) on a candidate kernel."""
    path = Path(kernel_path)
    if err := stage1_static_check(path.read_text(encoding="utf-8")):
        return VerifyResult(False, "1_static_ast", err)

    import torch

    op = get_op(op_name)
    dtype = op.DEFAULT_DTYPE
    try:
        fn = _load_entrypoint(path, op.ENTRYPOINT)
    except Exception as exc:
        return VerifyResult(False, "2_smoke", f"Import/load failed: {exc}")

    max_err = 0.0
    stages = [
        ("2_smoke", [("smoke", *op.smoke_inputs(device=device, dtype=dtype))]),
        ("3_multi_shape", op.sweep_inputs(device=device, dtype=dtype)),
        ("4_edge_cases", op.edge_inputs(device=device, dtype=dtype)),
    ]
    for stage_name, cases in stages:
        try:
            for label, args, kwargs in cases:
                err = _check_case(fn, op.reference, args, kwargs, op.RTOL, op.ATOL, label)
                max_err = max(max_err, err)
        except Exception as exc:
            return VerifyResult(False, stage_name, str(exc))

    try:
        args, kwargs = op.smoke_inputs(device=device, dtype=dtype)
        a1 = tuple(t.clone() if isinstance(t, torch.Tensor) else t for t in args)
        a2 = tuple(t.clone() if isinstance(t, torch.Tensor) else t for t in args)
        out1, out2 = fn(*a1, **kwargs), fn(*a2, **kwargs)
        if not torch.equal(out1, out2):
            return VerifyResult(False, "5_determinism", "Non-deterministic output across identical runs")
        if any(isinstance(o, torch.Tensor) and not torch.equal(o, a) for o, a in zip(args, a1)):
            return VerifyResult(False, "5_determinism", "Kernel mutated input tensor in-place")
    except Exception as exc:
        return VerifyResult(False, "5_determinism", str(exc))

    latency_ms = None
    if bench:
        try:
            import triton

            b_args, b_kwargs = op.bench_inputs(device=device, dtype=dtype)
            latency_ms = float(triton.testing.do_bench(lambda: fn(*b_args, **b_kwargs)))
        except Exception as exc:
            return VerifyResult(False, "bench", f"Benchmark failed: {exc}", max_abs_err=max_err)

    return VerifyResult(True, None, "All 5 verification stages passed.", max_abs_err=max_err, latency_ms=latency_ms)


def baseline_info(op_name: str, device: str = "cuda") -> dict:
    """Profile active CUDA GPU and measure eager + torch.compile baselines in-subprocess."""
    import torch
    import triton
    from hw_profile import format_hw_prompt, get_gpu_profile, roofline_ms

    op = get_op(op_name)
    prof = get_gpu_profile(0)
    b_args, b_kwargs = op.bench_inputs(device=device, dtype=op.DEFAULT_DTYPE)
    nbytes = op.total_bytes(*b_args, **b_kwargs)
    floor = roofline_ms(nbytes, prof.peak_hbm_bw_gbps)
    eager_ms = float(triton.testing.do_bench(lambda: op.reference(*b_args, **b_kwargs)))
    compile_ms = None
    try:
        compiled = torch.compile(op.reference)
        compiled(*b_args, **b_kwargs)
        torch.cuda.synchronize()
        compile_ms = float(triton.testing.do_bench(lambda: compiled(*b_args, **b_kwargs)))
    except Exception:
        pass
    chip_slug = re.sub(r"[^a-z0-9]+", "_", prof.name.lower()).strip("_")
    return {
        "backend": "triton_gpu",
        "chip_name": f"{prof.name} ({prof.arch})",
        "chip_slug": chip_slug,
        "peak_hbm_bw_gbps": prof.peak_hbm_bw_gbps,
        "nbytes": nbytes,
        "roofline_ms": floor,
        "eager_ms": eager_ms,
        "compiler_ms": compile_ms,
        "compiler_name": "torch.compile",
        "dispatch_ms": 0.005,
        "scale": "default",
        "hw_block": format_hw_prompt(prof, op.OP_NAME, nbytes),
        "signature_doc": op.SIGNATURE_DOC,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify a candidate Triton kernel.")
    parser.add_argument("--op", required=True, help="Target op name (rmsnorm, swiglu, w4a16)")
    parser.add_argument("--kernel", default=None, help="Path to candidate kernel .py file")
    parser.add_argument("--device", default="cuda", help="Target device (default: cuda)")
    parser.add_argument("--bench", action="store_true", help="Also run triton.testing.do_bench")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable VERIFY_JSON line")
    parser.add_argument("--baseline-json", action="store_true", help="Profile GPU + baselines and emit BASELINE_JSON")
    cli = parser.parse_args()
    if cli.baseline_json:
        print(f"BASELINE_JSON:{json.dumps(baseline_info(cli.op, cli.device))}")
        raise SystemExit(0)
    if not cli.kernel:
        parser.error("--kernel is required unless --baseline-json is set")
    res = verify_kernel(cli.kernel, cli.op, cli.device, bench=cli.bench)
    print(f"VERIFY_JSON:{json.dumps(asdict(res))}" if cli.json else res)
    raise SystemExit(0 if res.passed else 1)
