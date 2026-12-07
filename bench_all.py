"""Verify and benchmark all winning kernels (Triton + raw CUDA/PTX) vs Eager, torch.compile, and roofline."""

import importlib.util
from pathlib import Path
import torch
import triton

from hw_profile import achieved_bw_gbps, get_gpu_profile, roofline_ms
from ops import AVAILABLE_OPS, get_op
from verify import VerifyResult, _check_case, verify_kernel


def _bench_compile(op, args, kwargs) -> float | None:
    try:
        fn = torch.compile(op.reference)
        fn(*args, **kwargs)
        torch.cuda.synchronize()
        return float(triton.testing.do_bench(lambda: fn(*args, **kwargs)))
    except Exception:
        return None


def _verify_cuda_kernel(kpath: Path, op, device: str = "cuda") -> VerifyResult:
    """Run Stages 2-5 (smoke, multi-shape sweep, edge cases, determinism) + do_bench on a CUDA C++ kernel."""
    spec = importlib.util.spec_from_file_location("_cuda_kernel", kpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, op.ENTRYPOINT)
    dtype = op.DEFAULT_DTYPE

    max_err = 0.0
    stages = [
        ("2_smoke", [("smoke", *op.smoke_inputs(device=device, dtype=dtype))]),
        ("3_multi_shape", op.sweep_inputs(device=device, dtype=dtype)),
        ("4_edge_cases", op.edge_inputs(device=device, dtype=dtype)),
    ]
    for stage_name, cases in stages:
        try:
            for label, args, kwargs in cases:
                max_err = max(max_err, _check_case(fn, op.reference, args, kwargs, op.RTOL, op.ATOL, label))
        except Exception as exc:
            return VerifyResult(False, stage_name, str(exc))

    try:
        args, kwargs = op.smoke_inputs(device=device, dtype=dtype)
        a1 = tuple(t.clone() if isinstance(t, torch.Tensor) else t for t in args)
        a2 = tuple(t.clone() if isinstance(t, torch.Tensor) else t for t in args)
        if not torch.equal(fn(*a1, **kwargs), fn(*a2, **kwargs)):
            return VerifyResult(False, "5_determinism", "Non-deterministic output across identical runs")
    except Exception as exc:
        return VerifyResult(False, "5_determinism", str(exc))

    b_args, b_kwargs = op.bench_inputs(device=device, dtype=dtype)
    ms = float(triton.testing.do_bench(lambda: fn(*b_args, **b_kwargs)))
    return VerifyResult(True, None, "PASS", max_abs_err=max_err, latency_ms=ms)


def _print_row(label, floor, eager, comp, res, nbytes, peak_bw):
    comp_s = f"{comp:.4f} ms" if comp else "N/A"
    floor_s = f"{floor:.4f} ms" if floor else "N/A"
    if not res.passed or res.latency_ms is None:
        print(f"| **{label}** | {floor_s} | {eager:.4f} ms | {comp_s} | FAIL | — | — | {res.failed_stage}: {res.message} |")
        return
    ms = res.latency_ms
    gbps = achieved_bw_gbps(nbytes, ms)
    pct = f"{100.0 * gbps / peak_bw:.1f}%" if peak_bw else "N/A"
    spd = f"{comp / ms:.2f}x" if comp else "N/A"
    print(f"| **{label}** | {floor_s} | {eager:.4f} ms | {comp_s} | **{ms:.4f} ms** | **{spd}** | **{pct}** ({gbps:.1f} GB/s) | PASS (err={res.max_abs_err:.2e}) |")


def main() -> None:
    prof = get_gpu_profile(0)
    bw_str = f"{prof.peak_hbm_bw_gbps:.0f} GB/s" if prof.peak_hbm_bw_gbps else "Unknown"
    print(f"GPU: {prof.name} ({prof.arch}) | SMs: {prof.sm_count} | SRAM/block: {prof.sram_per_block_kb} KB | Peak BW: {bw_str}\n")
    print("| Op | Roofline | Eager PyTorch | `torch.compile` | Custom Kernel | Speedup vs Compile | % Peak HBM BW | Status |")
    print("|---|---:|---:|---:|---:|---:|---:|---|")

    for op_name in AVAILABLE_OPS:
        op = get_op(op_name)
        b_args, b_kwargs = op.bench_inputs(device="cuda", dtype=op.DEFAULT_DTYPE)
        nbytes = op.total_bytes(*b_args, **b_kwargs)
        floor = roofline_ms(nbytes, prof.peak_hbm_bw_gbps)
        eager = float(triton.testing.do_bench(lambda: op.reference(*b_args, **b_kwargs)))
        comp = _bench_compile(op, b_args, b_kwargs)

        kpath = Path("winners") / f"winning_{op_name}.py"
        if kpath.exists():
            res = verify_kernel(kpath, op_name, device="cuda", bench=True)
            _print_row(f"{op_name} (Triton)", floor, eager, comp, res, nbytes, prof.peak_hbm_bw_gbps)

        cuda_path = Path("winners") / f"winning_{op_name}_cuda.py"
        if cuda_path.exists():
            res_cu = _verify_cuda_kernel(cuda_path, op, device="cuda")
            _print_row(f"{op_name} (CUDA+PTX)", floor, eager, comp, res_cu, nbytes, prof.peak_hbm_bw_gbps)


if __name__ == "__main__":
    main()
