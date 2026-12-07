"""5-stage anti-cheat verification gate + auto-calibrated TPU benchmarker for JAX Pallas kernels."""

import argparse
import ast
from dataclasses import asdict, dataclass
import importlib.util
import json
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FORBIDDEN_IMPORTS = {"tpu.pallas_kernels", "ops", "ctypes", "subprocess", "importlib", "torch", "triton"}
FORBIDDEN_BUILTINS = {"eval", "exec", "__import__"}
FORBIDDEN_HOST_OPS = {"silu", "sigmoid", "logistic", "rsqrt", "dot", "dot_general", "matmul", "einsum", "rms_norm"}

OP_META = {
    "rmsnorm": {
        "entrypoint": "rmsnorm_kernel",
        "rtol": 2e-2,
        "atol": 2e-2,
        "signature_doc": (
            "def rmsnorm_kernel(x: jax.Array, weight: jax.Array, eps: float = 1e-6) -> jax.Array:\n"
            "    # x: (M, N) bfloat16, weight: (N,) bfloat16 -> (M, N) bfloat16; fp32 accumulation inside Pallas"
        ),
    },
    "swiglu": {
        "entrypoint": "swiglu_kernel",
        "rtol": 2e-2,
        "atol": 2e-2,
        "signature_doc": (
            "def swiglu_kernel(gate: jax.Array, up: jax.Array) -> jax.Array:\n"
            "    # gate, up: (M, N) bfloat16 -> (M, N) bfloat16; SiLU(gate) * up in fp32 inside Pallas"
        ),
    },
    "w4a16": {
        "entrypoint": "w4a16_gemv",
        "rtol": 3e-2,
        "atol": 3e-2,
        "signature_doc": (
            "def w4a16_gemv(x: jax.Array, qweight: jax.Array, scales: jax.Array) -> jax.Array:\n"
            "    # x: (M, K) bf16, qweight: (K, N//8) uint32 (8x4-bit, zp=8), scales: (1, N) bf16 -> (M, N) bf16"
        ),
    },
}


@dataclass(frozen=True)
class VerifyResult:
    passed: bool
    failed_stage: str | None
    message: str
    max_abs_err: float = 0.0
    latency_ms: float | None = None


def _collect_pallas_kernel_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            attr = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if attr == "pallas_call" and node.args and isinstance(node.args[0], ast.Name):
                names.add(node.args[0].id)
            if attr == "pallas_call":
                for kw in node.keywords:
                    if kw.arg == "kernel" and isinstance(kw.value, ast.Name):
                        names.add(kw.value.id)
    return names


def stage1_static_check(source: str, entrypoint: str) -> str | None:
    """Stage 1: AST check requiring pallas_call and blocking host-side JAX fallbacks."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"

    has_pallas_call = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(alias.name == b or alias.name.startswith(f"{b}.") for b in FORBIDDEN_IMPORTS):
                    return f"Forbidden import: '{alias.name}'"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(mod == b or mod.startswith(f"{b}.") for b in FORBIDDEN_IMPORTS):
                return f"Forbidden import from '{mod}'"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_BUILTINS:
                return f"Forbidden dynamic call: '{node.func.id}'"
            attr = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if attr == "pallas_call":
                has_pallas_call = True

    if not has_pallas_call:
        return "No pl.pallas_call(...) kernel invocation found."

    # Verify host wrapper does not bypass Pallas with direct JAX compute ops.
    kernel_names = _collect_pallas_kernel_names(tree)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == entrypoint:
            # Inspect statements directly inside entrypoint, skipping nested Pallas kernel defs.
            stack = list(node.body)
            while stack:
                cur = stack.pop()
                if isinstance(cur, ast.FunctionDef) and (cur.name in kernel_names or cur.name.startswith("_")):
                    continue
                if isinstance(cur, ast.MatMult):
                    return f"Forbidden '@' outside Pallas kernel in '{entrypoint}'"
                if isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute):
                    if cur.func.attr in FORBIDDEN_HOST_OPS:
                        return f"Forbidden host-side fallback '.{cur.func.attr}()' outside Pallas kernel"
                stack.extend(ast.iter_child_nodes(cur))
    return None


def _load_entrypoint(kernel_path: Path, entrypoint: str):
    spec = importlib.util.spec_from_file_location("_candidate_pallas_kernel", kernel_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from {kernel_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, entrypoint):
        raise AttributeError(f"Candidate missing required entrypoint '{entrypoint}'")
    return getattr(mod, entrypoint)


def _bench_ms(fn, args, warmup: int = 5, iters: int = 100) -> float:
    import jax

    for _ in range(warmup):
        out = fn(*args)
    jax.block_until_ready(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn(*args)
    jax.block_until_ready(out)
    return (time.perf_counter() - t0) * 1000.0 / iters


def _calibrate_dispatch_ms() -> float:
    import jax
    import jax.numpy as jnp

    noop = jax.jit(lambda a: a)
    x = jnp.zeros((8, 128), jnp.bfloat16)
    return _bench_ms(noop, (x,), warmup=5, iters=100)


def _op_bundle(op_name: str, scale: str):
    import jax
    import jax.numpy as jnp
    from tpu.pallas_kernels import (
        bytes_rmsnorm, bytes_swiglu, bytes_w4a16,
        ref_rmsnorm, ref_swiglu, ref_w4a16,
    )

    dtype = jnp.bfloat16
    key = jax.random.PRNGKey(42)

    def mk_rms(k, m, n):
        k1, k2 = jax.random.split(k)
        return (jax.random.normal(k1, (m, n), dtype), jax.random.normal(k2, (n,), dtype) * 0.5 + 1.0)

    def mk_swi(k, m, n):
        k1, k2 = jax.random.split(k)
        return (jax.random.normal(k1, (m, n), dtype), jax.random.normal(k2, (m, n), dtype))

    def mk_w4(k, m, kk, n):
        k1, k2, k3 = jax.random.split(k, 3)
        return (
            jax.random.normal(k1, (m, kk), dtype),
            jax.random.randint(k2, (kk, n // 8), 0, 2**31 - 1, dtype=jnp.uint32),
            jax.random.normal(k3, (1, n), dtype) * 0.01,
        )

    if op_name == "rmsnorm":
        b_args = mk_rms(key, 4096, 8192) if scale == "70b" else mk_rms(key, 1024, 4096)
        return ref_rmsnorm, bytes_rmsnorm, b_args, [
            ("2_smoke", [("smoke_16x4096", mk_rms(key, 16, 4096))]),
            ("3_multi_shape", [
                ("decode_1x4096", mk_rms(key, 1, 4096)),
                ("nonpow2_17x3072", mk_rms(key, 17, 3072)),
                ("odd_64x4097", mk_rms(key, 64, 4097)),
            ]),
            ("4_edge_cases", [
                ("all_zeros", (jnp.zeros((8, 4096), dtype), jnp.ones((4096,), dtype))),
                ("large_500", (jnp.full((8, 4096), 500.0, dtype), jnp.ones((4096,), dtype))),
            ]),
        ]
    if op_name == "swiglu":
        b_args = mk_swi(key, 2048, 14336) if scale == "70b" else mk_swi(key, 256, 14336)
        return ref_swiglu, bytes_swiglu, b_args, [
            ("2_smoke", [("smoke_16x4096", mk_swi(key, 16, 4096))]),
            ("3_multi_shape", [
                ("decode_1x14336", mk_swi(key, 1, 14336)),
                ("odd_64x4097", mk_swi(key, 64, 4097)),
            ]),
            ("4_edge_cases", [
                ("all_zeros", (jnp.zeros((8, 4096), dtype), jnp.zeros((8, 4096), dtype))),
                ("neg_large", (jnp.full((8, 4096), -50.0, dtype), jnp.ones((8, 4096), dtype))),
            ]),
        ]
    if op_name == "w4a16":
        b_args = mk_w4(key, 1, 8192, 28672) if scale == "70b" else mk_w4(key, 1, 4096, 4096)
        return ref_w4a16, bytes_w4a16, b_args, [
            ("2_smoke", [("smoke_1x1024x1024", mk_w4(key, 1, 1024, 1024))]),
            ("3_multi_shape", [
                ("decode_1x4096x4096", mk_w4(key, 1, 4096, 4096)),
                ("nonpow2_1x1536x3072", mk_w4(key, 1, 1536, 3072)),
                ("batched_4x2048x2048", mk_w4(key, 4, 2048, 2048)),
            ]),
            ("4_edge_cases", [
                ("centered_8s", (
                    jax.random.normal(key, (1, 1024), dtype),
                    jnp.full((1024, 128), jnp.uint32(0x88888888), dtype=jnp.uint32),
                    jnp.full((1, 1024), 1e-3, dtype),
                )),
            ]),
        ]
    raise ValueError(f"Unknown op: {op_name}")


def _resolve_scale(op_name: str, requested: str, peak_bw: float | None, dispatch_ms: float) -> str:
    if requested in ("70b", "8b"):
        return requested
    from tpu.hw_profile_tpu import roofline_ms

    _, bytes_fn, b_args_8b, _ = _op_bundle(op_name, "8b")
    floor_8b = roofline_ms(bytes_fn(*b_args_8b), peak_bw) or 0.0
    # Auto-upscale to 70b whenever 8b roofline is below 3x host dispatch floor.
    return "70b" if floor_8b < 3.0 * dispatch_ms else "8b"


def baseline_info(op_name: str, scale: str = "auto") -> dict:
    import jax
    from tpu.hw_profile_tpu import get_tpu_profile, roofline_ms

    prof = get_tpu_profile()
    dispatch_ms = _calibrate_dispatch_ms()
    eff_scale = _resolve_scale(op_name, scale, prof.peak_hbm_bw_gbps, dispatch_ms)
    ref_fn, bytes_fn, b_args, _ = _op_bundle(op_name, eff_scale)
    nbytes = bytes_fn(*b_args)
    floor = roofline_ms(nbytes, prof.peak_hbm_bw_gbps)
    eager_ms = _bench_ms(ref_fn, b_args, warmup=2, iters=20)
    xla_ms = _bench_ms(jax.jit(ref_fn), b_args)
    chip_slug = re.sub(r"[^a-z0-9]+", "_", prof.name.lower()).strip("_")
    bw_s = f"{prof.peak_hbm_bw_gbps:.0f} GB/s" if prof.peak_hbm_bw_gbps else "Unknown"
    hw_block = (
        f"Hardware: {prof.name} (x{prof.chip_count}) | MXU: {prof.mxu_dims} | VMEM: {prof.vmem_mb} MB | "
        f"VREG file: 128 KB (32x 8x128x4B) | Peak HBM BW: {bw_s} | Dispatch floor: {dispatch_ms:.4f} ms\n"
        f"Op: {op_name} (scale={eff_scale}) | Min HBM traffic: {nbytes / 1e6:.2f} MB | "
        f"Theoretical Roofline: {floor:.4f} ms"
    )
    return {
        "backend": "pallas_tpu",
        "chip_name": f"{prof.name} (x{prof.chip_count})",
        "chip_slug": chip_slug,
        "peak_hbm_bw_gbps": prof.peak_hbm_bw_gbps,
        "nbytes": nbytes,
        "roofline_ms": floor,
        "eager_ms": eager_ms,
        "compiler_ms": xla_ms,
        "compiler_name": "jax.jit (XLA)",
        "dispatch_ms": dispatch_ms,
        "scale": eff_scale,
        "hw_block": hw_block,
        "signature_doc": OP_META[op_name]["signature_doc"],
    }


def verify_kernel(kernel_path: str | Path, op_name: str, scale: str = "70b", bench: bool = False) -> VerifyResult:
    meta = OP_META[op_name]
    path = Path(kernel_path)
    if err := stage1_static_check(path.read_text(encoding="utf-8"), meta["entrypoint"]):
        return VerifyResult(False, "1_static_ast", err)

    import jax
    import jax.numpy as jnp

    try:
        fn = _load_entrypoint(path, meta["entrypoint"])
    except Exception as exc:
        return VerifyResult(False, "2_smoke", f"Import/load failed: {exc}")

    ref_fn, _, b_args, stages = _op_bundle(op_name, scale if scale in ("70b", "8b") else "70b")
    max_err = 0.0
    for stage_name, cases in stages:
        try:
            for label, args in cases:
                out = fn(*args)
                ref = ref_fn(*args)
                jax.block_until_ready(out)
                if out.shape != ref.shape or out.dtype != ref.dtype:
                    raise AssertionError(f"[{label}] Metadata mismatch {out.shape}/{out.dtype} vs {ref.shape}/{ref.dtype}")
                if not bool(jnp.all(jnp.isfinite(out))):
                    raise AssertionError(f"[{label}] Output contains NaN or Inf")
                err = float(jnp.max(jnp.abs(out.astype(jnp.float32) - ref.astype(jnp.float32))))
                max_err = max(max_err, err)
                if not bool(jnp.allclose(out.astype(jnp.float32), ref.astype(jnp.float32), rtol=meta["rtol"], atol=meta["atol"])):
                    raise AssertionError(f"[{label}] allclose failed (max_abs_err={err:.4e})")
        except Exception as exc:
            return VerifyResult(False, stage_name, str(exc).splitlines()[0][:240], max_abs_err=max_err)

    try:
        _, smoke_args = stages[0][1][0]
        o1, o2 = fn(*smoke_args), fn(*smoke_args)
        if not bool(jnp.array_equal(o1, o2)):
            return VerifyResult(False, "5_determinism", "Non-deterministic output across identical runs", max_abs_err=max_err)
    except Exception as exc:
        return VerifyResult(False, "5_determinism", str(exc).splitlines()[0][:240], max_abs_err=max_err)

    latency_ms = None
    if bench:
        try:
            latency_ms = _bench_ms(fn, b_args)
        except Exception as exc:
            return VerifyResult(False, "bench", f"Benchmark failed: {str(exc).splitlines()[0][:200]}", max_abs_err=max_err)

    return VerifyResult(True, None, "All 5 verification stages passed.", max_abs_err=max_err, latency_ms=latency_ms)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Verify & benchmark a candidate JAX Pallas TPU kernel.")
    ap.add_argument("--op", required=True, choices=tuple(OP_META))
    ap.add_argument("--kernel", default=None)
    ap.add_argument("--scale", choices=("auto", "70b", "8b"), default="auto")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--baseline-json", action="store_true")
    cli = ap.parse_args()
    if cli.baseline_json:
        print(f"BASELINE_JSON:{json.dumps(baseline_info(cli.op, cli.scale))}")
        raise SystemExit(0)
    if not cli.kernel:
        ap.error("--kernel is required unless --baseline-json is set")
    res = verify_kernel(cli.kernel, cli.op, scale=cli.scale, bench=cli.bench)
    print(f"VERIFY_JSON:{json.dumps(asdict(res))}" if cli.json else res)
    raise SystemExit(0 if res.passed else 1)
